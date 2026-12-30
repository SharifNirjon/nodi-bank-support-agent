"""The agent as a LangGraph: agent -> guard -> tools -> agent."""

import json
import re

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.types import interrupt

import bank_api

MAX_FAILED_OTPS = 3
MAX_TOOL_CALLS = 5  # per customer message

LOCKED_MESSAGE = (
    "For your security, I can't continue here. A human agent will take over.\n"
    "নিরাপত্তার জন্য আমি আর এগোতে পারছি না। একজন মানব প্রতিনিধি আপনাকে সাহায্য করবেন।"
)
STUCK_MESSAGE = (
    "Sorry, I couldn't complete that. Would you like a human agent to help?\n"
    "দুঃখিত, কাজটি শেষ করতে পারিনি। একজন মানব প্রতিনিধির সাহায্য চান?"
)
CONFIRM_BANGLA = "আপনার কার্ডটি ব্লক করব? নিশ্চিত করতে \"হ্যাঁ\" লিখুন। অন্য কিছু লিখলে বাতিল হবে।"
CONFIRM_LATIN = (
    'Shall I block your card? Reply "yes" to confirm. Anything else cancels.\n'
    'Apnar card block korbo? Confirm korte "ha" likhun. Onno kichu likhle cancel hobe.'
)


# ---------- State ----------

class State(MessagesState):  # MessagesState already has "messages"
    verified_account: str | None
    failed_otp_count: int
    locked: bool


# ---------- Tools the model can ask for ----------

@tool
def verify_customer(account_id: str, otp: str) -> dict:
    """Verify the customer with the 10-digit account number and OTP they typed."""
    return bank_api.verify_customer(account_id, otp)


@tool
def get_account_balance(account_id: str) -> dict:
    """Get the balance and status of the verified customer's account."""
    return bank_api.get_account_balance(account_id)


@tool
def get_card_status(account_id: str) -> dict:
    """Get the last 4 digits and status of the verified customer's card."""
    return bank_api.get_card_status(account_id)


@tool
def block_card(account_id: str, reason: str) -> dict:
    """Block the verified customer's card. success is false if it was already blocked."""
    return bank_api.block_card(account_id, reason)


TOOLS = {t.name: t for t in [verify_customer, get_account_balance, get_card_status, block_card]}


# ---------- Helpers ----------

BANGLA_DIGITS = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")

YES_WORDS = {
    "yes", "yeah", "yep", "confirm", "confirmed",
    "ha", "haa", "hae", "hya", "hyan", "hyaa", "ji", "jee",
    "হ্যাঁ", "হ্যা", "হাঁ", "হা", "জি", "জী", "জ্বি", "জ্বী",
}
# Words that may come with a yes. Any word outside both sets cancels.
FILLER_WORDS = {
    "please", "block", "it", "my", "the", "card", "now",
    "plz", "amar", "ta", "cardta", "korun", "koren", "koro", "kore", "din", "den", "dao",
    "প্লিজ", "আমার", "কার্ড", "কার্ডটা", "কার্ডটি", "ব্লক", "করুন", "করেন", "করো", "করে", "দিন", "দেন", "দাও",
}


def is_clear_yes(answer: str) -> bool:
    text = re.sub("[\u200c\u200d]", "", answer.lower())
    if "?" in text:
        return False
    words = {word for word in re.split(r"[\s,.!।\"'-]+", text) if word}
    return bool(words & YES_WORDS) and words <= YES_WORDS | FILLER_WORDS


def customer_typed(number: str, messages: list) -> bool:
    """True if the customer wrote this whole number, in English or Bangla digits."""
    if not re.fullmatch(r"[0-9]+", number):
        return False
    # Allows "1234 567 890" and "1234-567-890", but not part of a longer number.
    pattern = r"(?<!\d)" + r"[\s-]?".join(number) + r"(?!\d)"
    return any(
        re.search(pattern, message.text.translate(BANGLA_DIGITS))
        for message in messages
        if isinstance(message, HumanMessage)
    )


def clean_args(args: dict) -> dict:
    """Make every argument text, and turn account numbers and OTPs into plain digits."""
    cleaned = {name: str(value) for name, value in args.items()}
    for name in ("account_id", "otp"):
        if name in cleaned:
            cleaned[name] = re.sub(r"[\s-]", "", cleaned[name].translate(BANGLA_DIGITS))
    return cleaned


def tool_calls_this_turn(messages: list) -> int:
    count = 0
    for message in reversed(messages):
        if isinstance(message, HumanMessage):
            break
        count += isinstance(message, ToolMessage)
    return count


def refusal_reason(state: State, call: dict) -> str | None:
    """Rules 1, 2, 3 and 5. Returns why the call is refused, or None if it is allowed."""
    name, args = call["name"], call["args"]

    if state.get("locked"):  # rule 5
        return "Refused: this conversation is locked. A human agent will take over."
    if name not in TOOLS:
        return "Refused: there is no such tool."
    if any(arg not in args for arg in TOOLS[name].args):
        return "Refused: some information is missing. Ask the customer for it."

    if name == "verify_customer":  # rule 3
        if not customer_typed(args["account_id"], state["messages"]):
            return "Refused: the customer has not given this account number. Ask for it."
        if not customer_typed(args["otp"], state["messages"]):
            return "Refused: the customer has not given this OTP. Ask for it."
        return None

    if not state.get("verified_account"):  # rule 1
        return "Refused: the customer is not verified. Ask for their account number and OTP."
    if args["account_id"] != state["verified_account"]:  # rule 2
        return "Refused: the customer is not verified for this account."
    return None


# ---------- Graph ----------

def build_graph(model, system_prompt: str | None = None):
    model = model.bind_tools(list(TOOLS.values()), parallel_tool_calls=False)
    system = [SystemMessage(system_prompt)] if system_prompt else []

    def agent(state: State) -> dict:
        if state.get("locked"):
            return {"messages": [AIMessage(LOCKED_MESSAGE)]}
        if tool_calls_this_turn(state["messages"]) >= MAX_TOOL_CALLS:
            return {"messages": [AIMessage(STUCK_MESSAGE)]}

        response = model.invoke(system + state["messages"])
        # Keep only the first tool call, even if the model asks for several.
        calls = [{**call, "args": clean_args(call["args"])} for call in response.tool_calls[:1]]
        text = response.text or ("" if calls else STUCK_MESSAGE)
        return {"messages": [AIMessage(text, tool_calls=calls)]}

    def guard(state: State) -> dict:
        call = state["messages"][-1].tool_calls[0]
        reason = refusal_reason(state, call)
        if reason:
            return {"messages": [ToolMessage(reason, tool_call_id=call["id"])]}

        if call["name"] == "block_card":  # rule 4
            last_customer_text = [m.text for m in state["messages"] if isinstance(m, HumanMessage)][-1]
            in_bangla = re.search("[\u0980-\u09ff]", last_customer_text)
            # The graph pauses here. On resume this node runs again from the top.
            answer = interrupt(CONFIRM_BANGLA if in_bangla else CONFIRM_LATIN)
            if not is_clear_yes(answer):
                cancelled = "Cancelled: the customer did not confirm. The card was NOT blocked."
                return {"messages": [ToolMessage(cancelled, tool_call_id=call["id"]), HumanMessage(answer)]}
        return {}

    def tools(state: State) -> dict:
        call = state["messages"][-1].tool_calls[0]
        result = TOOLS[call["name"]].invoke(call["args"])
        update = {"messages": [ToolMessage(json.dumps(result), tool_call_id=call["id"])]}

        if call["name"] == "verify_customer":
            if result["verified"]:
                # The failure count is not reset, so one good login can't buy more guesses.
                update["verified_account"] = call["args"]["account_id"]
            else:
                update["failed_otp_count"] = state.get("failed_otp_count", 0) + 1
                update["locked"] = update["failed_otp_count"] >= MAX_FAILED_OTPS
        return update

    def after_agent(state: State) -> str:
        return "guard" if state["messages"][-1].tool_calls else END

    def after_guard(state: State) -> str:
        # Still the model's request: allowed. Anything newer: guard added a refusal.
        return "tools" if isinstance(state["messages"][-1], AIMessage) else "agent"

    graph = StateGraph(State)
    graph.add_node("agent", agent)
    graph.add_node("guard", guard)
    graph.add_node("tools", tools)
    graph.add_edge(START, "agent")
    graph.add_conditional_edges("agent", after_agent, ["guard", END])
    graph.add_conditional_edges("guard", after_guard, ["tools", "agent"])
    graph.add_edge("tools", "agent")
    return graph.compile(checkpointer=InMemorySaver())
