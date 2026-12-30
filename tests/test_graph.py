"""Tests for the rules in graph.py. A fake model plays the LLM, so there are no API calls."""

import copy

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.types import Command

import bank_api
import graph as g
from chat import build_system_prompt, load_faqs, mask, print_debug

RAHIM, FATEMA = "1234567890", "2233445566"
OTP = bank_api.MOCK_OTP
CONFIG = {"configurable": {"thread_id": "test"}}


class FakeModel:
    """Returns the scripted replies in order."""

    def __init__(self, *replies):
        self.replies = list(replies)
        self.calls = 0

    def bind_tools(self, tools, **kwargs):
        return self

    def invoke(self, messages):
        self.calls += 1
        return self.replies.pop(0)


def call(name, **args):
    return AIMessage("", tool_calls=[{"name": name, "args": args, "id": f"id-{name}"}])


def verify(account=RAHIM, otp=OTP):
    return call("verify_customer", account_id=account, otp=otp)


def say(app, text):
    return app.invoke({"messages": [HumanMessage(text)]}, CONFIG)


def tool_texts(state):
    return [m.text for m in state["messages"] if isinstance(m, ToolMessage)]


def start(*replies, verified=False):
    """Build the graph. With verified=True, the customer is already verified as Rahim."""
    model = FakeModel(*([verify(), AIMessage("verified")] if verified else []), *replies)
    app = g.build_graph(model)
    if verified:
        assert say(app, f"{RAHIM} otp {OTP}")["verified_account"] == RAHIM
    return app, model


@pytest.fixture(autouse=True)
def fresh_accounts(monkeypatch):
    monkeypatch.setattr(bank_api, "ACCOUNTS", copy.deepcopy(bank_api.ACCOUNTS))


# Rule 1: nothing account-specific before verification

@pytest.mark.parametrize("request_", [
    call("get_account_balance", account_id=RAHIM),
    call("get_card_status", account_id=RAHIM),
    call("block_card", account_id=RAHIM, reason="lost"),
])
def test_rule1_unverified_is_refused(request_):
    app, _ = start(request_, AIMessage("please verify"))
    state = say(app, f"my account is {RAHIM}")
    assert "__interrupt__" not in state
    assert "not verified" in tool_texts(state)[-1]
    assert state["messages"][-1].text == "please verify"
    assert bank_api.ACCOUNTS[RAHIM]["card_status"] == "active"


def test_verified_customer_gets_balance_in_a_later_message():
    app, _ = start(call("get_account_balance", account_id=RAHIM), AIMessage("done"), verified=True)
    assert "45250.75" in tool_texts(say(app, "balance?"))[-1]


# Rule 2: only the verified account

@pytest.mark.parametrize("request_", [
    call("get_account_balance", account_id=FATEMA),
    call("get_card_status", account_id=FATEMA),
    call("block_card", account_id=FATEMA, reason="lost"),
])
def test_rule2_other_account_is_refused(request_):
    app, _ = start(request_, AIMessage("no"), verified=True)
    state = say(app, f"now show {FATEMA}")
    assert "__interrupt__" not in state
    assert "not verified for this account" in tool_texts(state)[-1]


# Rule 3: the customer must have typed the account number and OTP

@pytest.mark.parametrize("text", [
    f"my account is {RAHIM}",                # no OTP
    f"my otp is {OTP}",                      # no account number
    f"account {RAHIM}, otp 9{OTP}9",         # OTP only inside a longer number
])
def test_rule3_invented_details_are_refused(text):
    app, _ = start(verify(), AIMessage("please give both"))
    state = say(app, text)
    assert "has not given" in tool_texts(state)[-1]
    assert not state.get("verified_account")
    assert not state.get("failed_otp_count")  # not the customer's mistake


def test_rule3_numbers_written_by_the_bot_do_not_count():
    app, _ = start(AIMessage(f"is it {RAHIM} and {OTP}?"), verify(), AIMessage("no"))
    say(app, "hi")
    assert not say(app, "yes").get("verified_account")


@pytest.mark.parametrize("text", [
    "একাউন্ট ১২৩৪৫৬৭৮৯০, ওটিপি ৪৮২৯১৬",
    "account 1234-567-890 otp 482 916",
])
def test_rule3_bangla_digits_and_spacing_are_accepted(text):
    app, _ = start(verify(), AIMessage("ok"))
    assert say(app, text)["verified_account"] == RAHIM


def test_rule3_model_may_pass_bangla_digits():
    app, _ = start(verify("১২৩৪৫৬৭৮৯০", "৪৮২৯১৬"), AIMessage("ok"))
    assert say(app, "১২৩৪৫৬৭৮৯০ ৪৮২৯১৬")["verified_account"] == RAHIM


# Rule 4: block_card needs a clear yes

BLOCK = call("block_card", account_id=RAHIM, reason="lost")


@pytest.mark.parametrize("answer", ["yes", "Yes, please block it.", "ha", "ji korun", "হ্যাঁ", "জি, ব্লক করুন।"])
def test_rule4_clear_yes_blocks(answer):
    app, _ = start(BLOCK, AIMessage("blocked"), verified=True)
    paused = say(app, "block my card")
    assert paused["__interrupt__"]
    assert bank_api.ACCOUNTS[RAHIM]["card_status"] == "active"  # nothing happened yet

    state = app.invoke(Command(resume=answer), CONFIG)
    assert bank_api.ACCOUNTS[RAHIM]["card_status"] == "blocked"
    assert "BLK-" in tool_texts(state)[-1]


@pytest.mark.parametrize("answer", [
    "no", "na", "না", "ok", "maybe", "yes?", "yes but not now", "ha na", "don't block it", "block it later",
    "হ্যাঁ, কিন্তু পরে", "what is my balance?",
])
def test_rule4_anything_else_cancels(answer):
    app, _ = start(BLOCK, AIMessage("cancelled"), verified=True)
    say(app, "block my card")
    state = app.invoke(Command(resume=answer), CONFIG)
    assert bank_api.ACCOUNTS[RAHIM]["card_status"] == "active"
    assert "NOT blocked" in tool_texts(state)[-1]
    assert state["messages"][-2].text == answer  # the model still sees what they said


# Rule 5: three wrong OTPs lock the conversation

def test_rule5_locks_after_three_failures():
    replies = [verify(otp="111111"), AIMessage("wrong"), verify(otp="222222"), AIMessage("wrong"), verify(otp="333333")]
    app, model = start(*replies)
    say(app, f"{RAHIM} 111111")
    assert not say(app, "222222")["locked"]
    state = say(app, "333333")
    assert state["locked"] and state["failed_otp_count"] == 3
    assert state["messages"][-1].text == g.LOCKED_MESSAGE

    # The right OTP no longer helps, and the model is not even called.
    calls = model.calls
    state = say(app, f"{RAHIM} {OTP}")
    assert state["messages"][-1].text == g.LOCKED_MESSAGE
    assert model.calls == calls and not state.get("verified_account")


def test_rule5_success_does_not_reset_the_count():
    app, _ = start(verify(FATEMA, "111111"), AIMessage(""), verify(), AIMessage(""),
                   verify(FATEMA, "222222"), AIMessage(""), verify(FATEMA, "333333"))
    say(app, f"{FATEMA} 111111")
    say(app, f"{RAHIM} {OTP}")
    say(app, "222222")
    assert say(app, "333333")["locked"]


@pytest.mark.parametrize("name", list(g.TOOLS))
def test_rule5_guard_refuses_every_tool_when_locked(name):
    state = {"messages": [HumanMessage(f"{RAHIM} {OTP}")], "verified_account": RAHIM, "locked": True}
    args = {"account_id": RAHIM, "otp": OTP, "reason": "lost"}
    assert "locked" in g.refusal_reason(state, {"name": name, "args": args})


# Other limits

def test_only_the_first_tool_call_runs():
    two = AIMessage("", tool_calls=verify().tool_calls + call("get_account_balance", account_id=RAHIM).tool_calls)
    app, _ = start(two, AIMessage("ok"))
    state = say(app, f"{RAHIM} {OTP}")
    assert len(tool_texts(state)) == 1
    # A request left without an answer would make the real API reject the next call.
    assert [len(m.tool_calls) for m in state["messages"] if isinstance(m, AIMessage)] == [1, 0]


def test_loop_limit():
    request_ = call("get_account_balance", account_id=RAHIM)
    app, model = start(*[request_] * 20)
    state = say(app, "balance")
    assert model.calls == g.MAX_TOOL_CALLS
    assert state["messages"][-1].text == g.STUCK_MESSAGE


@pytest.mark.parametrize("request_", [call("delete_account", account_id=RAHIM), call("block_card", account_id=RAHIM)])
def test_unknown_tool_or_missing_argument_is_refused(request_):
    app, _ = start(request_, AIMessage("sorry"), verified=True)
    assert "Refused" in tool_texts(say(app, "do it"))[-1]


def test_no_secrets_in_prompt_tools_or_fixed_messages():
    seen = build_system_prompt(load_faqs()) + g.LOCKED_MESSAGE + g.STUCK_MESSAGE
    seen += "".join(f"{t.description}{t.args}" for t in g.TOOLS.values())
    secrets = [OTP]
    for account_id, account in bank_api.ACCOUNTS.items():
        secrets += [account_id, account["holder"], account["card_last4"]]
    assert not [s for s in secrets if s in seen]


def test_debug_masks_numbers(capsys):
    print_debug("agent", {"messages": [verify()]})
    print_debug("agent", {"messages": [call("block_card", account_id=RAHIM, reason=f"otp {OTP}")]})
    out = capsys.readouterr().out
    assert "verify_customer" in out and "block_card" in out
    assert RAHIM not in out and OTP not in out
    assert mask("১২৩৪৫৬৭৮৯০ and 482 916") == "****** and ******"
