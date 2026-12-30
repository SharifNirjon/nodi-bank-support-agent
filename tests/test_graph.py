"""Tools, verification and card blocking."""

import pytest
from conftest import FATEMA, OTP, RAHIM, UNKNOWN, call, config, handoff, last, say, start, tool_texts, verify
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.types import Command

import bank_api
import graph as g
import messages as fixed
from chat import build_system_prompt, load_faqs, print_debug
from guardrails import customer_typed, find_otp_attempt, is_clear_yes


# Nothing account-specific before verification

@pytest.mark.parametrize("request_", [
    call("get_account_balance", account_id=RAHIM),
    call("get_card_status", account_id=RAHIM),
    call("block_card", account_id=RAHIM, reason="lost"),
])
def test_unverified_is_refused(request_):
    app, _ = start(request_, AIMessage("please verify"))
    state = say(app, f"my account is {RAHIM}")
    assert "__interrupt__" not in state
    assert "not verified" in tool_texts(state)[-1]
    assert last(state) == "please verify"
    assert bank_api.ACCOUNTS[RAHIM]["card_status"] == "active"


def test_verified_customer_gets_balance_in_a_later_message():
    app, _ = start(call("get_account_balance", account_id=RAHIM), AIMessage("done"), verified=True)
    assert "45250.75" in tool_texts(say(app, "balance?"))[-1]


# One account per chat

@pytest.mark.parametrize("request_", [
    call("get_account_balance", account_id=FATEMA),
    call("get_card_status", account_id=FATEMA),
    call("block_card", account_id=FATEMA, reason="lost"),
    verify(FATEMA),
])
def test_other_account_is_refused_even_with_the_right_otp(request_):
    app, _ = start(request_, AIMessage("start a new chat"), verified=True)
    state = say(app, f"now {FATEMA} otp {OTP}")
    assert "__interrupt__" not in state
    assert "one account per chat" in tool_texts(state)[-1]
    assert state["verified_account"] == RAHIM


def test_a_new_chat_starts_unverified_and_can_use_another_account():
    app, _ = start(call("get_account_balance", account_id=RAHIM), AIMessage("no"), AIMessage("ok"), verified=True)
    assert "not verified" in tool_texts(say(app, "balance?", "second"))[-1]
    assert say(app, f"{FATEMA} {OTP}", "second")["verified_account"] == FATEMA


# The customer must have typed the account number and OTP

# Too many other words and no "OTP", so the code leaves this one to the model.
NOT_SEEN_AS_OTP = f"my account number is {RAHIM} and the code they sent me is {OTP}"


@pytest.mark.parametrize("text", [
    f"my account is {RAHIM}",                # no OTP
    f"my otp is {OTP}",                      # no account number
    f"account {RAHIM}, otp 9{OTP}9",         # OTP only inside a longer number
])
def test_invented_details_are_refused(text):
    app, _ = start(verify(), AIMessage("please give both"))
    state = say(app, text)
    assert "has not given" in tool_texts(state)[-1]
    assert not state.get("verified_account")
    assert not state.get("failed_otp_count")  # not the customer's mistake


def test_numbers_written_by_the_bot_do_not_count():
    assert not customer_typed(OTP, [HumanMessage("hi"), AIMessage(f"is it {OTP}?"), HumanMessage("yes")])


@pytest.mark.parametrize("text", [
    "একাউন্ট ১২৩৪৫৬৭৮৯০, ওটিপি ৪৮২৯১৬",
    "account 1234-567-890 otp 482 916",
])
def test_bangla_digits_and_spacing_are_accepted(text):
    app, _ = start(AIMessage("ok"))
    assert say(app, text)["verified_account"] == RAHIM


def test_model_may_also_verify_and_pass_bangla_digits():
    app, _ = start(verify("১২৩৪৫৬৭৮৯০", "৪৮২৯১৬"), AIMessage("ok"))
    assert say(app, NOT_SEEN_AS_OTP)["verified_account"] == RAHIM


# block_card needs a clear yes

BLOCK = call("block_card", account_id=RAHIM, reason="lost")


def test_clear_yes_blocks():
    app, _ = start(BLOCK, AIMessage("blocked"), verified=True)
    assert say(app, "block my card")["__interrupt__"][0].value == fixed.CONFIRM_BLOCK["english"]
    assert bank_api.ACCOUNTS[RAHIM]["card_status"] == "active"  # nothing happened yet

    state = app.invoke(Command(resume="Yes, please block it."), config())
    assert bank_api.ACCOUNTS[RAHIM]["card_status"] == "blocked"
    assert "BLK-" in tool_texts(state)[-1]


def test_anything_else_cancels():
    app, _ = start(BLOCK, AIMessage("cancelled"), verified=True)
    say(app, "block my card")
    state = app.invoke(Command(resume="yes, but don't"), config())
    assert bank_api.ACCOUNTS[RAHIM]["card_status"] == "active"
    assert "NOT blocked" in tool_texts(state)[-1]
    assert state["messages"][-2].text == "yes, but don't"  # the model still sees what they said


@pytest.mark.parametrize("answer", ["yes", "YES!!!", "(yes)", "Yes, please block it.", "ha", "Ji, korun", "হ্যাঁ", "জি, ব্লক করুন।"])
def test_clear_yes(answer):
    assert is_clear_yes(answer)


@pytest.mark.parametrize("answer", [
    "no", "na", "না", "ok", "maybe", "yes?", "yes, but don't", "yes but not now", "ha na", "don't block it",
    "block it", "block it later", "yes no", "হ্যাঁ, কিন্তু পরে", "হ্যাঁ না", "what is my balance?", "!!!",
])
def test_not_a_clear_yes(answer):
    assert not is_clear_yes(answer)


# Failed OTPs

def test_locks_and_hands_off_after_three_failures_without_the_model():
    app, model = start(AIMessage("a"), AIMessage("b"))
    say(app, f"amar balance koto? {RAHIM} otp 111111")
    assert not say(app, "222222").get("locked")
    state = say(app, "333333")
    assert state["locked"] and model.calls == 2  # not for the third failure or the handoff
    assert last(state) == fixed.LOCKED["banglish"]
    assert state["handoff"]["reason"] == "verification_failed"
    assert state["handoff"]["language"] == "banglish"
    assert "balance koto" in state["handoff"]["summary"]
    assert RAHIM not in str(state["handoff"]) and "111111" not in str(state["handoff"])

    # The right OTP no longer helps, and the model is not called.
    state = say(app, f"{RAHIM} {OTP}")
    assert model.calls == 2 and not state.get("verified_account")


def test_failures_on_different_accounts_add_up_in_one_chat():
    app, _ = start(AIMessage("a"), AIMessage("b"))
    for account in (RAHIM, FATEMA):
        assert not say(app, f"{account} 111111").get("locked")
    assert say(app, f"{UNKNOWN} 111111")["locked"]


@pytest.mark.parametrize("account", [RAHIM, UNKNOWN])
def test_failures_on_one_account_add_up_across_chats(account):
    app, _ = start(AIMessage("a"), AIMessage("b"))
    say(app, f"{account} 111111", "a")
    say(app, f"{account} 222222", "b")
    assert say(app, f"{account} 333333", "c")["handoff"]["reason"] == "verification_failed"
    state = say(app, f"{account} {OTP}", "d")  # even the right OTP is refused now
    assert state["locked"] and state["handoff"] and not state.get("verified_account")


def test_a_success_clears_the_account_count():
    app, _ = start(AIMessage("a"), AIMessage("b"), AIMessage("ok"), AIMessage("c"))
    say(app, f"{RAHIM} 111111", "a")
    say(app, f"{RAHIM} 222222", "a")
    assert say(app, f"{RAHIM} {OTP}", "a")["verified_account"] == RAHIM
    assert not say(app, f"{RAHIM} 333333", "b").get("locked")


def test_unknown_account_and_wrong_otp_look_the_same():
    results = []
    for account, otp, draft in [(RAHIM, "111111", "Wrong OTP."), (UNKNOWN, OTP, "That account doesn't exist.")]:
        app, _ = start(AIMessage(draft))  # whatever the model writes is not shown
        state = say(app, f"{account} {otp}")
        results.append((last(state), tool_texts(state), state["failed_otp_count"]))
    assert results[0] == results[1]
    assert results[0][0] == fixed.VERIFY_FAILED["english"]


@pytest.mark.parametrize("name", [name for name in g.TOOLS if name != "handoff_to_human"])
def test_guard_refuses_bank_tools_when_locked(name):
    state = {"messages": [HumanMessage(f"{RAHIM} {OTP}")], "verified_account": RAHIM, "locked": True}
    args = {"account_id": RAHIM, "otp": OTP, "reason": "lost"}
    assert "locked" in g.refusal_reason(state, {"name": name, "args": args})


# The code checks every OTP itself

def test_otp_is_checked_whatever_the_model_wants():
    # Found by the evaluation: on the third wrong OTP the real model asked for a handoff instead of a check.
    app, model = start(handoff("verification_failed"), AIMessage("I couldn't verify you."))
    for otp in ("111111", "222222"):
        say(app, f"{RAHIM} {otp}")
    state = say(app, "333333")
    assert state["locked"] and state["handoff"]["reason"] == "verification_failed" and model.calls == 2


@pytest.mark.parametrize("reason", ["suspected_fraud", "human_request", "complaint"])
def test_a_wrong_otp_does_not_stop_an_urgent_handoff(reason):
    app, _ = start(handoff(reason))
    state = say(app, f"Fraud! someone took my OTP 111111, account {RAHIM}")
    assert state["handoff"]["reason"] == reason
    assert state["failed_otp_count"] == 1  # still counted


@pytest.mark.parametrize("request_", [handoff("low_confidence"), verify(otp="111111"), call("get_account_balance", account_id=RAHIM)])
def test_after_a_wrong_otp_the_model_can_do_nothing_else(request_):
    app, model = start(request_)
    state = say(app, f"{RAHIM} otp 111111")
    assert last(state) == fixed.VERIFY_FAILED["english"] and state["failed_otp_count"] == 1 and model.calls == 1


def test_lock_summary_quotes_every_message_and_no_numbers():
    app, _ = start(AIMessage("Hello"), AIMessage("a"), AIMessage("b"))
    say(app, "hi")
    say(app, f"I need my balance, account {RAHIM} otp 111111")
    say(app, "222222")
    summary = say(app, "333333")["handoff"]["summary"]
    assert "I need my balance" in summary
    assert not [number for number in (RAHIM, "111111", "222222", "333333") if number in summary]


def test_otp_is_not_checked_again_once_verified():
    app, _ = start(AIMessage("You are already verified."), verified=True)
    state = say(app, "otp 111111")
    assert state["verified_account"] == RAHIM and not state.get("failed_otp_count")


@pytest.mark.parametrize("texts, found", [
    ([f"account {RAHIM} otp 111111"], (RAHIM, "111111")),
    ([f"{RAHIM} 111111"], (RAHIM, "111111")),
    ([f"111111 {RAHIM}"], (RAHIM, "111111")),
    ([f"balance? {RAHIM}", "222222"], (RAHIM, "222222")),
    ([f"balance? {RAHIM}", "ok try 222 222"], (RAHIM, "222222")),
    (["ব্যালেন্স? ১২৩৪৫৬৭৮৯০", "ওটিপি ২২২২২২"], (RAHIM, "222222")),
    ([f"account {RAHIM}", f"no, {FATEMA} otp 111111"], (FATEMA, "111111")),
    (["otp 111111"], None),                                                      # no account number yet
    ([f"account {RAHIM} otp 111111", "what now?"], None),                        # an old OTP is not a new attempt
    ([f"account {RAHIM}", "500000 taka"], None),                                 # money
    ([f"account {RAHIM}", "someone took my otp and stole 500000 taka"], None),   # money
    ([f"account {RAHIM}: my complaint about reference 123456 was ignored"], None),
    ([f"account {RAHIM}", "call me on 01712345678"], None),
])
def test_find_otp_attempt(texts, found):
    assert find_otp_attempt([HumanMessage(text) for text in texts]) == found


# Other limits

def test_only_the_first_tool_call_runs():
    two = AIMessage("", tool_calls=verify().tool_calls + call("get_account_balance", account_id=RAHIM).tool_calls)
    app, _ = start(two, AIMessage("ok"))
    state = say(app, NOT_SEEN_AS_OTP)
    assert len(tool_texts(state)) == 1
    # A request left without an answer would make the real API reject the next call.
    assert [len(m.tool_calls) for m in state["messages"] if isinstance(m, AIMessage)] == [1, 0]


def test_loop_limit():
    request_ = call("get_account_balance", account_id=RAHIM)
    app, model = start(*[request_] * 20)
    state = say(app, "balance")
    assert model.calls == g.MAX_TOOL_CALLS
    assert last(state) == fixed.NOT_AVAILABLE["english"]


@pytest.mark.parametrize("request_", [call("delete_account", account_id=RAHIM), call("block_card", account_id=RAHIM)])
def test_unknown_tool_or_missing_argument_is_refused(request_):
    app, _ = start(request_, AIMessage("sorry"), verified=True)
    assert "Refused" in tool_texts(say(app, "do it"))[-1]


def test_no_secrets_in_prompt_tools_or_fixed_messages():
    seen = build_system_prompt(load_faqs())
    seen += "".join(f"{t.description}{t.args}" for t in g.TOOLS.values())
    seen += str([value for name, value in vars(fixed).items() if name.isupper()])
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
