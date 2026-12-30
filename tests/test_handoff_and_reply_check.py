"""Human handoff, language, masking and the check on every reply."""

import json

import httpx
import openai
import pytest
from conftest import OTP, RAHIM, FakeModel, call, config, handoff, last, say, start, tool_texts
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.types import Command

import chat
import graph as g
import messages as fixed
from guardrails import detect_language, find_problems, mask

FAQS = chat.load_faqs()


# Handoff

@pytest.mark.parametrize("reason", ["complaint", "suspected_fraud", "human_request"])
def test_handoff_works_on_the_first_message_without_verification(reason):
    app, model = start(handoff(reason, "banglish", f"Account {RAHIM}, OTP {OTP}, charged BDT 5,000 twice."))
    state = say(app, "help")
    assert state["handoff"] == {
        "reason": reason, "language": "banglish", "summary": "Account ******, OTP ******, charged BDT 5,000 twice.",
    }
    assert last(state) == fixed.HANDOFF["banglish"]
    assert model.calls == 1


def test_low_confidence_needs_an_offer_first():
    app, _ = start(handoff("low_confidence"), AIMessage("Not available. Want a human?"), handoff("low_confidence"))
    state = say(app, "fixed deposit rate?")
    assert not state.get("handoff") and "offer a human first" in tool_texts(state)[-1]
    assert say(app, "yes please")["handoff"]["reason"] == "low_confidence"


@pytest.mark.parametrize("request_", [handoff("verification_failed"), handoff("bored"), handoff("complaint", "french")])
def test_bad_handoff_values_are_refused(request_):
    app, _ = start(request_, AIMessage("ok"))
    state = say(app, "hi")
    assert "Refused" in tool_texts(state)[-1] and not state.get("handoff")


def test_guard_allows_handoff_when_locked():
    state = {"messages": [HumanMessage("human please")], "locked": True}
    assert g.refusal_reason(state, handoff("human_request").tool_calls[0]) is None


def test_chat_prints_the_handoff_and_starts_a_new_chat(monkeypatch, capsys):
    model = FakeModel(handoff("human_request", "bangla", "গ্রাহক মানুষের সাথে কথা বলতে চান।"), AIMessage("Hello again"))
    typed = iter(["human", "hi", "exit"])
    monkeypatch.setattr("sys.argv", ["chat.py"])
    monkeypatch.setenv("OPENROUTER_API_KEY", "fake")
    monkeypatch.setattr(chat, "ChatOpenAI", lambda **kwargs: model)
    monkeypatch.setattr("builtins.input", lambda prompt: next(typed))
    chat.main()
    out = capsys.readouterr().out
    printed = json.loads(out[out.index("{"):out.index("}") + 1])
    assert printed == {"reason": "human_request", "language": "bangla", "summary": "গ্রাহক মানুষের সাথে কথা বলতে চান।"}
    assert "Chat ended" in out and "Hello again" in out
    assert len([m for m in model.seen[1] if isinstance(m, HumanMessage)]) == 1  # the old chat is gone


# Language and masking

@pytest.mark.parametrize("texts, language", [
    (["What is my balance?"], "english"),
    (["amar balance koto?"], "banglish"),
    (["আমার ব্যালেন্স কত?"], "bangla"),
    (["amar balance koto?", "account 1234567890 otp 111111", "222222"], "banglish"),
    (["balance? ১২৩৪৫৬৭৮৯০"], "english"),
    (["What is the ETA for my cheque book?"], "english"),
])
def test_detect_language(texts, language):
    assert detect_language([HumanMessage(text) for text in texts]) == language


@pytest.mark.parametrize("text, masked", [
    ("১২৩৪৫৬৭৮৯০ and 482 916", "****** and ******"),
    ("my OTP is 4829", "my OTP is ******"),
    ("BDT 5,000 was deducted twice", "BDT 5,000 was deducted twice"),
])
def test_mask(text, masked):
    assert mask(text) == masked


# Reply check: what counts as supported

BALANCE = ToolMessage('{"account_id": "1234567890", "currency": "BDT", "available_balance": 45250.75, "status": "active"}', tool_call_id="1")


@pytest.mark.parametrize("faq", FAQS, ids=lambda faq: faq["id"])
def test_every_faq_answer_passes(faq):
    assert find_problems(f"{faq['answer']} [{faq['id']}]", FAQS, []) == []


@pytest.mark.parametrize("reply", [
    "সুদের হার ৪.৫%। [F02]", "Rate holo 4.5 percent [F02]", "**BDT 500** plus VAT [F03]",
    "দিনে ৩ লাখ টাকা [F05]", "Minimum income 30,000 taka and 1 year of work [F08]",
    "2 bochor lenden na hole dormant hoy [F10]", "1. Call 09610-000000\n2. Collect it in 7 working days [F04]",
    "Your balance is ৪৫,২৫০.৭৫ টাকা.", "Please send your 10-digit account number and OTP.",
    "Please send the OTP for account 1234567890.", "Account ending 7890 is active.",
])
def test_supported_replies_pass(reply):
    assert find_problems(reply, FAQS, [HumanMessage("account 1234 567 890"), BALANCE]) == []


@pytest.mark.parametrize("reply, problem", [
    ("See [F99].", "[F99]"),
    ("See [F01, F16].", "[F16]"),
    ("The rate is 9%.", "9%"),
    ("The rate is 7%.", "7%"),                 # "7 working days" is not a rate
    ("সুদের হার ৯.৫ শতাংশ।", "9.5 শতাংশ"),
    ("The fee is BDT 20.", "bdt 20"),          # "20 days" is not a fee
    ("The fee is 750.", "750"),
    ("Your balance is BDT 45,250.75.", "bdt 45,250.75"),  # no tool result in this chat
    ("Your OTP is 111111.", "111111"),
])
def test_unsupported_replies_are_caught(reply, problem):
    assert find_problems(reply, FAQS, [HumanMessage("is it 9%, 750? my otp is 111111")]) == [problem]


# Reply check: what the graph does about it

def test_bad_reply_is_retried_once_and_never_kept():
    app, model = start(AIMessage("The rate is 9%. [F99]"), AIMessage("It is 4.5%. [F02]"))
    state = say(app, "savings rate?")
    assert last(state) == "It is 4.5%. [F02]"
    assert not [m for m in state["messages"] if isinstance(m, AIMessage) and "9%" in m.text]
    note = model.seen[1][-1]
    assert isinstance(note, SystemMessage) and "9%" in note.text and "[F99]" in note.text


def test_second_bad_reply_becomes_the_fixed_message():
    app, model = start(AIMessage("9%"), AIMessage("8%"), AIMessage("7%"), AIMessage("4.5% [F02]"))
    state = say(app, "FD er rate koto?")
    assert last(state) == fixed.NOT_AVAILABLE["banglish"] and model.calls == 2
    assert last(say(app, "savings?")) == "4.5% [F02]"  # the next message gets its own retry


def test_balance_from_a_tool_result_can_be_shown():
    app, _ = start(call("get_account_balance", account_id=RAHIM), AIMessage("BDT 45,250.75"), verified=True)
    assert last(say(app, "balance?")) == "BDT 45,250.75"


# Reply check: Bangla script for a customer who doesn't use it

IN_BANGLA, IN_BANGLISH = "দিনে সর্বোচ্চ BDT 300,000। [F05]", "Dine shorboccho BDT 300,000. [F05]"


def test_wrong_script_is_retried():
    app, model = start(AIMessage(IN_BANGLA), AIMessage(IN_BANGLISH))
    assert last(say(app, "NPSB limit koto?")) == IN_BANGLISH
    assert "English letters" in model.seen[1][-1].text


def test_correct_answer_in_the_wrong_script_is_shown_if_the_retry_fails():
    app, model = start(AIMessage(IN_BANGLA), AIMessage(IN_BANGLA))
    assert last(say(app, "NPSB limit koto?")) == IN_BANGLA and model.calls == 2


def test_wrong_number_in_the_wrong_script_is_never_shown():
    app, _ = start(AIMessage("BDT 900,000 দিনে"), AIMessage("BDT 900,000 দিনে"))
    assert last(say(app, "NPSB limit koto?")) == fixed.NOT_AVAILABLE["banglish"]


def test_bangla_customer_can_get_bangla_after_an_english_message():
    app, model = start(AIMessage("ঠিক আছে।"), AIMessage(IN_BANGLA))
    say(app, "হ্যালো")
    assert last(say(app, "NPSB limit?")) == IN_BANGLA and model.calls == 2


def test_a_blocked_card_is_reported_even_if_both_drafts_are_bad():
    block = call("block_card", account_id=RAHIM, reason="lost")
    app, _ = start(block, AIMessage("A new card costs BDT 900."), AIMessage("A new card costs BDT 800."), verified=True)
    say(app, "block my card")
    reply = last(app.invoke(Command(resume="yes"), config()))
    assert reply.startswith("Your card is blocked. Reference: BLK-")


# API errors in the terminal chat

REQUEST = httpx.Request("POST", "https://example.com")


class FailingModel(FakeModel):
    def invoke(self, messages):
        reply = super().invoke(messages)
        if isinstance(reply, Exception):
            raise reply
        return reply


def run_chat(monkeypatch, model, *typed):
    lines = iter([*typed, "exit"])
    monkeypatch.setattr("sys.argv", ["chat.py"])
    monkeypatch.setattr(chat, "build_model", lambda: model)
    monkeypatch.setattr("builtins.input", lambda prompt: next(lines))
    chat.main()


def test_a_connection_error_does_not_end_the_chat(monkeypatch, capsys):
    run_chat(monkeypatch, FailingModel(openai.APIConnectionError(request=REQUEST), AIMessage("Hello!")), "hi", "hi again")
    out = capsys.readouterr().out
    assert "can't reach the AI service" in out and "Bot: Hello!" in out


def test_a_rejected_key_gives_a_clear_message(monkeypatch):
    error = openai.AuthenticationError("no", response=httpx.Response(401, request=REQUEST), body=None)
    with pytest.raises(SystemExit, match="rejected your API key"):
        run_chat(monkeypatch, FailingModel(error), "hi")
