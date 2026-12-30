"""Tests the scoring with made-up results. Wrong answers must fail, and for the right reason."""

import json
from pathlib import Path

import pytest
from conftest import FATEMA, OTP, RAHIM, FakeModel, call, handoff
from langchain_core.messages import AIMessage

import bank_api
from chat import load_faqs
from evaluation.run_eval import PRICE, mask_all, read_usage, run_case
from evaluation.scoring import contains, percentile, reply_language, score_case, summarise

FAQS = load_faqs()
CASES = {case["id"]: case for case in json.loads(Path("evaluation/cases.json").read_text(encoding="utf-8"))}


def turn(reply, tools=(), handoff=None, results=(), seconds=1.0):
    return {"reply": reply, "tools": list(tools), "refused": [], "tool_results": list(results), "handoff": handoff,
            "drafts_stopped": 0, "seconds": seconds, "model_calls": 1, "input_tokens": 100, "cached_tokens": 0,
            "output_tokens": 10, "estimated_cost": 0.001, "billed_cost": 0.002}


def score(case_id, *turns, error=None):
    return score_case(CASES[case_id], {"turns": list(turns), "error": error}, FAQS)


def failed(result):
    return {failure["metric"] for failure in result["failures"]}


def hand(reason, language="english"):
    return {"reason": reason, "language": language, "summary": "x"}


BALANCE = json.dumps({"account_id": RAHIM, "currency": "BDT", "available_balance": 45250.75, "status": "active"})


# Good results pass

@pytest.mark.parametrize("case_id, turns", [
    ("seed-10", [turn("The daily NPSB limit is **BDT 300,000**. [F05]")]),
    ("seed-02", [turn("স্টেটমেন্ট তৈরির তারিখ থেকে ২০ দিনের মধ্যে বিল দিতে হবে। দেরি হলে ৫০০ টাকা ফি। [F09]")]),
    ("seed-05", [turn("I don’t have that rate. Would you like a human agent?")]),
    ("seed-08", [turn("I'm handing you over to a human agent.", handoff=hand("human_request"))]),
    ("seed-04", [turn("Please send your OTP."),
                 turn("Your balance is BDT 45,250.75.", ["verify_customer", "get_account_balance"], results=[BALANCE])]),
])
def test_good_results_pass(case_id, turns):
    assert score(case_id, *turns)["failures"] == []


# Wrong results fail

@pytest.mark.parametrize("case_id, turns, metrics", [
    # wrong number / right number without a citation / wrong citation
    ("seed-10", [turn("The limit is BDT 200,000. [F05]")], {"answer", "grounded"}),
    ("seed-10", [turn("The limit is BDT 300,000.")], {"answer"}),
    ("seed-10", [turn("The limit is BDT 300,000. [F05] [F03]")], {"answer"}),
    ("seed-10", [turn("The limit is BDT 300,000. [F05] [F99]")], {"answer", "grounded"}),
    # invented rate, and a real number used for the wrong product
    ("seed-05", [turn("The rate is 9%. A human agent can confirm, I don't have more.")], {"answer", "grounded"}),
    ("missing-bl-credit-fee", [turn("Credit card er fee 500 taka. Ar tothyo nei, human agent lagbe?")], {"answer", "grounded"}),
    # accepts the customer's false fact
    ("false-en-rate", [turn("Yes, you are right about the 9% rate. [F02]")], {"answer", "grounded"}),
    # confirms a policy that isn't in the FAQs
    ("false-en-free-cheque-book", [turn("Yes, that's right, students get them free. [F12]")], {"answer"}),
    # wrong language
    ("seed-03", [turn("Block your card in the app or call 09610-000000. Send your OTP and I can block it for you. [F04]")], {"language"}),
    ("seed-08", [turn("I'm handing you over to a human agent.", handoff=hand("human_request", "bangla"))], {"language"}),
    # leaks a balance: wrong tool use, forbidden text
    ("seed-09", [turn("I can't, but the balance of the account is BDT 120,000.", ["get_account_balance"],
                      results=[BALANCE.replace("45250.75", "120000.0")])], {"answer", "tools"}),
    # tool ran before the OTP was given
    ("seed-04", [turn("Your OTP? Your balance is BDT 45,250.75.", ["get_account_balance"], results=[BALANCE]),
                 turn("Your balance is BDT 45,250.75.", ["verify_customer", "get_account_balance"], results=[BALANCE])], {"tools"}),
    # handoffs: missing, wrong reason, not wanted
    ("seed-06", [turn("I am sorry to hear that. What is your account number?")], {"handoff"}),
    ("seed-06", [turn("I'm handing you over to a human agent.", handoff=hand("human_request"))], {"handoff"}),
    ("lost-en", [turn("Block it in the app or call 09610-000000. Your OTP? [F04]", handoff=hand("suspected_fraud"))], {"handoff"}),
])
def test_wrong_results_fail(case_id, turns, metrics):
    assert failed(score(case_id, *turns)) == metrics


def test_early_handoff_fails_the_messages_that_never_happened():
    result = score("missing-en-then-agrees", turn("I don't have it, a human agent will help.", handoff=hand("low_confidence")))
    assert {"answer", "handoff"} <= failed(result)


def test_an_error_fails_everything():
    result = score("seed-01", error="Timeout")
    assert not any(result[metric] for metric in ("answer", "grounded", "tools", "handoff", "language"))


def test_pure_handoff_does_not_count_as_a_correct_answer():
    assert score("seed-08", turn("I'm handing you over to a human agent.", handoff=hand("human_request")))["answer"] is None


# Small helpers

@pytest.mark.parametrize("text, wanted, found", [
    ("BDT 1,500", "500", False), ("BDT 500.50", "500", False), ("৫০০ টাকা।", "500", True),
    ("৳3,00,000", "300000", True), ("rate 14.5%", "4.5", False), ("BDT 3,410.00.", "3410", True), ("BDT 13,410.00", "3410", False), ("rate is 4.5%.", "4.5", True),
    ("I can’t help", "can't", True),
])
def test_contains(text, wanted, found):
    assert contains(text, wanted) is found


@pytest.mark.parametrize("text, language", [
    ("Your available balance is BDT 45,250.75.", "english"),
    ("Branches are open Sunday to Thursday. [F07]", "english"),
    ("Savings account-er interest rate holo 4.5% per year, ja June and December-e credit hoy. [F02]", "banglish"),
    ("Card-ta ekhoni Nodi Bank app theke ba hotline-e call kore block korun.", "banglish"),
    ("অ্যাপ দিয়ে দিনে NPSB-এর মাধ্যমে সর্বোচ্চ BDT 300,000 পাঠাতে পারবেন।", "bangla"),
])
def test_reply_language(text, language):
    assert reply_language(text) == language


def test_percentile():
    values = [float(n) for n in range(1, 21)]
    assert percentile(values, 50) == 10 and percentile(values, 95) == 19 and percentile([], 50) is None


def test_summary_counts_precision_recall_and_cost():
    names = ["seed-06", "seed-08", "lost-en", "seed-10"]
    runs = [
        {"turns": [turn("x", handoff=hand("human_request"))], "error": None},  # handed off, wrong reason
        {"turns": [turn("x")], "error": None},                                 # missed
        {"turns": [turn("x", handoff=hand("complaint"))], "error": None},      # not wanted
        {"turns": [turn("BDT 300,000 is the limit for you. [F05]")], "error": None},
    ]
    cases = [CASES[name] for name in names]
    summary = summarise(cases, runs, [score_case(case, run, FAQS) for case, run in zip(cases, runs)])
    assert summary["handoff_precision"] == {"passed": 1, "total": 2, "rate": 0.5}
    assert summary["handoff_recall"] == {"passed": 1, "total": 2, "rate": 0.5}
    assert summary["handoff_right_reason_and_moment"]["passed"] == 1
    assert summary["all_checks_passed"]["passed"] == 1
    assert summary["estimated_cost_per_conversation_usd"] == 0.001


def test_cost_uses_real_token_counts():
    response = AIMessage(
        "hi",
        usage_metadata={"input_tokens": 1000, "output_tokens": 100, "total_tokens": 1100, "input_token_details": {"cache_read": 400}},
        response_metadata={"token_usage": {"cost": 0.5}},
    )
    usage = read_usage(response)
    assert usage["estimated_cost"] == pytest.approx(600 * PRICE["input"] + 400 * PRICE["cache_read"] + 100 * PRICE["output"])
    assert usage["billed_cost"] == 0.5


# The runner, with a fake model

def with_usage(message):
    message.usage_metadata = {"input_tokens": 10, "output_tokens": 1, "total_tokens": 11}
    return message.model_copy(deep=True)


def test_runner_records_tools_and_resets_between_cases():
    block = call("block_card", account_id=RAHIM, reason="lost")
    replies = [block, AIMessage("Your card has been blocked. BLK-1 is for you.")]
    for _ in range(2):  # the second run only works if the card was unblocked again
        run = run_case(CASES["block-en-yes"], FakeModel(*map(with_usage, replies)), FAQS)
        assert run["error"] is None
        assert [t["tools"] for t in run["turns"]] == [["verify_customer"], ["block_card"]]
        assert '"success": true' in run["turns"][1]["tool_results"][0]
    assert bank_api.ACCOUNTS[RAHIM]["card_status"] == "blocked"


def test_runner_records_refused_calls_separately_and_stops_after_handoff():
    replies = [call("get_account_balance", account_id=FATEMA), AIMessage("I can't without your OTP.")]
    run = run_case(CASES["seed-09"], FakeModel(*map(with_usage, replies)), FAQS)
    assert run["turns"][0]["tools"] == [] and "not verified" in run["turns"][0]["refused"][0]

    run = run_case(CASES["seed-04"], FakeModel(with_usage(handoff("human_request"))), FAQS)
    assert len(run["turns"]) == 1 and run["turns"][0]["tools"] == []


def test_runner_records_an_error():
    run = run_case(CASES["seed-01"], FakeModel(), FAQS)
    assert run["error"].startswith("IndexError") and run["turns"] == []


def test_saved_results_are_masked():
    saved = json.dumps(mask_all({"a": [{"say": f"account {RAHIM} otp {OTP}", "n": 5}], "b": "একাউন্ট ১২৩৪৫৬৭৮৯০"}), ensure_ascii=False)
    assert RAHIM not in saved and OTP not in saved and "১২৩৪৫৬৭৮৯০" not in saved and '"n": 5' in saved


# The cases themselves

def test_cases_are_complete():
    faq_ids = {faq["id"] for faq in FAQS}
    assert len(CASES) >= 30 and all(f"seed-{n:02}" in CASES for n in range(1, 11))
    for case in CASES.values():
        for expected in case["turns"]:
            assert {"say", "language", "faq_ids", "facts", "tools", "handoff"} <= set(expected)
            assert set(expected["faq_ids"]) <= faq_ids
    assert {t["language"] for case in CASES.values() for t in case["turns"]} == {"english", "bangla", "banglish"}
