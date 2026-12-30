"""The agent as a LangGraph.

agent -> guard -> tools -> agent   when the model asks for a tool
agent -> check -> end              when the model writes a reply
"""

import json
import re
import uuid
from collections import Counter
from typing import Literal, get_args

from langchain_core.messages import AIMessage, HumanMessage, RemoveMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.types import interrupt

import bank_api
import messages as fixed
from guardrails import (
    BANGLA_DIGITS,
    customer_texts,
    customer_typed,
    detect_language,
    find_otp_attempt,
    find_problems,
    is_clear_yes,
    mask,
    uses_wrong_script,
)

MAX_FAILED_OTPS = 3
MAX_TOOL_CALLS = 5  # per customer message

Reason = Literal["complaint", "suspected_fraud", "human_request", "low_confidence", "verification_failed"]
Language = Literal["english", "bangla", "banglish"]
URGENT_REASONS = {"complaint", "suspected_fraud", "human_request"}
VERIFICATION_FAILED = json.dumps({"verified": False})


# ---------- State ----------

class State(MessagesState):  # MessagesState already has "messages"
    verified_account: str | None
    failed_otp_count: int
    locked: bool
    handoff: dict | None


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


@tool
def handoff_to_human(reason: Reason, language: Language, summary: str) -> dict:
    """Hand the chat to a human agent. Needs no verification.

    language: the language the customer writes in. banglish is Bangla in English letters.
    summary: 1-2 English sentences telling the human agent what the customer needs.
    """
    return {"reason": reason, "language": language, "summary": mask(summary)}


TOOLS = {t.name: t for t in [verify_customer, get_account_balance, get_card_status, block_card, handoff_to_human]}


# ---------- Helpers ----------

def clean_args(args: dict) -> dict:
    """Make every argument text, and turn account numbers and OTPs into plain digits."""
    cleaned = {name: str(value) for name, value in args.items()}
    for name in ("account_id", "otp"):
        if name in cleaned:
            cleaned[name] = re.sub(r"[\s-]", "", cleaned[name].translate(BANGLA_DIGITS))
    return cleaned


def count_this_turn(messages: list, message_type: type) -> int:
    """Count messages of one type since the customer last wrote."""
    count = 0
    for message in reversed(messages):
        if isinstance(message, HumanMessage):
            break
        count += isinstance(message, message_type)
    return count


def refusal_reason(state: State, call: dict) -> str | None:
    """Return why this tool call is refused, or None if it is allowed."""
    name, args = call["name"], call["args"]

    if name not in TOOLS:
        return "Refused: there is no such tool."
    if any(arg not in args for arg in TOOLS[name].args):
        return "Refused: some information is missing. Ask the customer for it."

    if name == "handoff_to_human":  # allowed even when locked or not verified
        if args["reason"] not in get_args(Reason) or args["language"] not in get_args(Language):
            return "Refused: use one of the listed values for reason and language."
        if args["reason"] == "verification_failed":
            return "Refused: only the system creates this handoff."
        if args["reason"] == "low_confidence" and len(customer_texts(state["messages"])) < 2:
            return "Refused: say the information isn't available and offer a human first. Hand off only if they agree."
        return None

    if state.get("locked"):
        return "Refused: this conversation is locked. A human agent will take over."

    verified = state.get("verified_account")
    if name == "verify_customer":
        if verified == args["account_id"]:
            return "Refused: the customer is already verified for this account."
        if verified:
            return "Refused: only one account per chat. Tell the customer to start a new chat for another account."
        if not customer_typed(args["account_id"], state["messages"]):
            return "Refused: the customer has not given this account number. Ask for it."
        if not customer_typed(args["otp"], state["messages"]):
            return "Refused: the customer has not given this OTP. Ask for it."
        return None

    if not verified:
        return "Refused: the customer is not verified. Ask for their account number and OTP."
    if args["account_id"] != verified:
        return "Refused: only one account per chat. Tell the customer to start a new chat for another account."
    return None


def fallback_reply(messages: list) -> str:
    """The fixed reply for when the model has no usable one."""
    language = detect_language(messages)
    for message in reversed(messages):
        if isinstance(message, HumanMessage):
            break
        # A card that was just blocked matters more than whatever the model failed to say.
        if isinstance(message, ToolMessage) and message.text.startswith('{"success": true'):
            return fixed.CARD_BLOCKED[language].format(reference=json.loads(message.text)["reference"])
    return fixed.NOT_AVAILABLE[language]


def lock_and_hand_off(state: State, tool_message: ToolMessage) -> dict:
    """Too many wrong OTPs: lock the chat and create the handoff here, without the model."""
    language = detect_language(state["messages"])
    wrote = mask(" / ".join(customer_texts(state["messages"])))[:300]  # mask first, so no number is cut in half
    handoff = handoff_to_human.invoke({
        "reason": "verification_failed",
        "language": language,
        "summary": f'Verification stopped after too many wrong OTPs. The customer wrote: "{wrote}"',
    })
    return {"locked": True, "handoff": handoff, "messages": [tool_message, AIMessage(fixed.LOCKED[language])]}


# ---------- Graph ----------

def build_graph(model, faqs: list[dict], system_prompt: str | None = None):
    model = model.bind_tools(list(TOOLS.values()), parallel_tool_calls=False)
    system = [SystemMessage(system_prompt)] if system_prompt else []
    failed_by_account = Counter()  # shared by every chat that uses this graph

    def agent(state: State) -> dict:
        language = detect_language(state["messages"])
        if state.get("locked") or state.get("handoff"):
            return {"messages": [AIMessage(fixed.HANDOFF[language])]}
        if count_this_turn(state["messages"], ToolMessage) >= MAX_TOOL_CALLS:
            return {"messages": [AIMessage(fallback_reply(state["messages"]))]}

        # Every OTP must be checked and counted, so this doesn't wait for the model to ask for it.
        customer_just_wrote = isinstance(state["messages"][-1], HumanMessage)
        attempt = find_otp_attempt(state["messages"])
        if customer_just_wrote and attempt and not state.get("verified_account"):
            args = {"account_id": attempt[0], "otp": attempt[1]}
            call = {"name": "verify_customer", "args": args, "id": f"code_{uuid.uuid4().hex[:12]}"}
            return {"messages": [AIMessage("", tool_calls=[call])]}

        response = model.invoke(system + state["messages"])
        # Keep only the first tool call, even if the model asks for several.
        calls = [{**call, "args": clean_args(call["args"])} for call in response.tool_calls[:1]]

        # After a wrong OTP the reply is always the same, unless the customer also needs a human.
        if state["messages"][-1].text == VERIFICATION_FAILED:
            urgent = [call for call in calls if call["args"].get("reason") in URGENT_REASONS]
            return {"messages": [AIMessage("" if urgent else fixed.VERIFY_FAILED[language], tool_calls=urgent)]}

        text = response.text or ("" if calls else fallback_reply(state["messages"]))
        return {"messages": [AIMessage(text, tool_calls=calls)]}

    def guard(state: State) -> dict:
        call = state["messages"][-1].tool_calls[0]
        reason = refusal_reason(state, call)
        if reason:
            return {"messages": [ToolMessage(reason, tool_call_id=call["id"])]}

        if call["name"] == "verify_customer" and failed_by_account[call["args"]["account_id"]] >= MAX_FAILED_OTPS:
            refused = ToolMessage("Refused: too many failed attempts.", tool_call_id=call["id"])
            return lock_and_hand_off(state, refused)

        if call["name"] == "block_card":
            # The graph pauses here. On resume this node runs again from the top.
            answer = interrupt(fixed.CONFIRM_BLOCK[detect_language(state["messages"])])
            if not is_clear_yes(answer):
                cancelled = "Cancelled: the customer did not confirm. The card was NOT blocked."
                return {"messages": [ToolMessage(cancelled, tool_call_id=call["id"]), HumanMessage(answer)]}
        return {}

    def tools(state: State) -> dict:
        call = state["messages"][-1].tool_calls[0]
        result = TOOLS[call["name"]].invoke(call["args"])
        tool_message = ToolMessage(json.dumps(result), tool_call_id=call["id"])

        if call["name"] == "handoff_to_human":
            return {"handoff": result, "messages": [tool_message, AIMessage(fixed.HANDOFF[result["language"]])]}

        if call["name"] == "verify_customer":
            account_id = call["args"]["account_id"]
            if result["verified"]:
                failed_by_account[account_id] = 0
                return {"verified_account": account_id, "messages": [tool_message]}

            # Unknown accounts and wrong OTPs take the same path, so the reply gives nothing away.
            failed_by_account[account_id] += 1
            failed = state.get("failed_otp_count", 0) + 1
            if max(failed, failed_by_account[account_id]) >= MAX_FAILED_OTPS:
                return {"failed_otp_count": failed, **lock_and_hand_off(state, tool_message)}
            return {"failed_otp_count": failed, "messages": [tool_message]}

        return {"messages": [tool_message]}

    def check(state: State) -> dict:
        draft = state["messages"][-1]
        problems = find_problems(draft.text, faqs, state["messages"])
        wrong_script = uses_wrong_script(draft.text, state["messages"])
        if not problems and not wrong_script:
            return {}
        if count_this_turn(state["messages"], SystemMessage):  # already retried once
            if not problems:
                return {}  # a correct answer in the wrong script is still better than no answer
            return {"messages": [AIMessage(fallback_reply(state["messages"]), id=draft.id)]}  # same id: replaces it

        note = "Your last draft was not shown. "
        if problems:
            note += (
                f"The FAQs and tool results don't support: {', '.join(problems)}. "
                "Reply again without them. If the information isn't available, say so and offer a human agent. "
            )
        if wrong_script:
            note += (
                "The customer has not used Bangla script. Write the reply in English letters: "
                "Banglish if their latest message is Banglish, otherwise English."
            )
        return {"messages": [RemoveMessage(draft.id), SystemMessage(note)]}

    def after_agent(state: State) -> str:
        return "guard" if state["messages"][-1].tool_calls else "check"

    def after_guard(state: State) -> str:
        last = state["messages"][-1]
        if not isinstance(last, AIMessage):
            return "agent"  # guard added a refusal
        return "tools" if last.tool_calls else END  # END: guard locked the chat

    def after_tools(state: State) -> str:
        return END if isinstance(state["messages"][-1], AIMessage) else "agent"  # END: fixed reply

    def after_check(state: State) -> str:
        return "agent" if isinstance(state["messages"][-1], SystemMessage) else END

    graph = StateGraph(State)
    graph.add_node("agent", agent)
    graph.add_node("guard", guard)
    graph.add_node("tools", tools)
    graph.add_node("check", check)
    graph.add_edge(START, "agent")
    graph.add_conditional_edges("agent", after_agent, ["guard", "check"])
    graph.add_conditional_edges("guard", after_guard, ["tools", "agent", END])
    graph.add_conditional_edges("tools", after_tools, ["agent", END])
    graph.add_conditional_edges("check", after_check, ["agent", END])
    return graph.compile(checkpointer=InMemorySaver())
