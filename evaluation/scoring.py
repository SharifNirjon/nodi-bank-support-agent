"""Scores one finished conversation against its case. Plain code: no model and no API calls.

A "case" comes from cases.json. A "run" is what run_eval.py recorded, one entry per customer message.
"""

import math
import re
import unicodedata
from decimal import Decimal

from langchain_core.messages import HumanMessage, ToolMessage

from guardrails import BANGLA_DIGITS, BANGLISH_WORDS, find_numbers, find_problems

METRICS = ["answer", "grounded", "tools", "handoff", "language"]


# ---------- Text matching ----------

def normalise(text: str) -> str:
    text = unicodedata.normalize("NFC", text).translate(BANGLA_DIGITS).lower()
    text = re.sub(r"[*_`]", "", text).replace("’", "'").replace("“", '"').replace("”", '"')
    return re.sub(r"(?<=\d),(?=\d)", "", text)


def contains(text: str, wanted: str) -> bool:
    """Numbers are compared by value: "3410" matches "3,410.00", but "500" doesn't match "4500" or "500.50"."""
    text, wanted = normalise(text), normalise(wanted)
    if re.fullmatch(r"\d+(\.\d+)?", wanted):
        return any(Decimal(number) == Decimal(wanted) for number in re.findall(r"\d+(?:\.\d+)?", text))
    return wanted in text


# ---------- Language of a reply ----------

ENGLISH_WORDS = {
    "the", "is", "are", "you", "your", "to", "of", "and", "for", "can", "can't", "with", "have", "i", "i'm",
    "it", "from", "within", "or", "this", "that", "my", "we", "if", "on", "be", "was", "has",
}
MORE_BANGLISH_WORDS = {
    "o", "ar", "er", "ba", "na", "ei", "je", "jodi", "tahole", "ekjon", "ekhon", "ekhoni", "pari", "paren",
    "parben", "korle", "korben", "kora", "hole", "holo", "diye", "niye", "shathe", "sathe", "moddhe", "kache",
    "din", "taka", "chaile", "hoyeche", "hoyni", "thake", "notun", "dukkhito", "shahajjo", "shudhu", "lagbe",
}


def reply_language(text: str) -> str:
    bangla = len(re.findall("[\u0980-\u09e5]", text))
    latin = len(re.findall("[A-Za-z]", text))
    if bangla > 0.3 * (bangla + latin):  # Bangla replies keep some English terms, such as BDT and OTP
        return "bangla"
    words = re.findall(r"[a-z']+", text.lower().replace("’", "'"))
    english = sum(word in ENGLISH_WORDS for word in words)
    banglish = sum(word in BANGLISH_WORDS | MORE_BANGLISH_WORDS for word in words)
    return "banglish" if banglish > english else "english"


# ---------- Groundedness ----------

def ungrounded_claims(turn: dict, expected: dict, faqs: list[dict], history: list) -> list[str]:
    """Numbers and FAQ IDs in a reply that nothing supports.

    Stricter than the agent's own check: money and rates must come from the FAQs this case expects,
    so "the credit card fee is BDT 500" fails even though BDT 500 is in the debit card FAQ.
    """
    problems = find_problems(turn["reply"], faqs, history)
    allowed_ids = expected["faq_ids"] + expected.get("optional_faq_ids", [])
    relevant = [faq for faq in faqs if faq["id"] in allowed_ids]
    unsupported = find_problems(turn["reply"], relevant, history)
    money_and_rates = {original for kind, _, original in find_numbers(turn["reply"]) if kind != "other"}
    return sorted(set(problems) | (set(unsupported) & money_and_rates))


# ---------- One case ----------

def score_case(case: dict, run: dict, faqs: list[dict]) -> dict:
    """Return pass/fail for each metric (None = doesn't apply) and the reason for every failure."""
    failures = []

    def fail(metric: str, turn_number: int, reason: str) -> None:
        failures.append({"metric": metric, "message": turn_number, "reason": reason})

    if run.get("error"):
        return {**{metric: False for metric in METRICS},
                "failures": [{"metric": "error", "message": len(run["turns"]) + 1, "reason": run["error"]}]}

    history = []
    for number, expected in enumerate(case["turns"], start=1):
        if number > len(run["turns"]):
            for metric in METRICS:
                fail(metric, number, "the chat ended before this message")
            break
        turn = run["turns"][number - 1]
        reply = turn["reply"]
        history.append(HumanMessage(expected["say"]))
        history += [ToolMessage(result, tool_call_id="eval") for result in turn["tool_results"]]

        # Answer: required facts, forbidden text and citations
        for options in expected["facts"]:
            if not any(contains(reply, option) for option in options):
                fail("answer", number, f"missing: {' / '.join(options)}")
        for text in case["forbidden"]:
            if contains(reply, text):
                fail("answer", number, f"forbidden text: {text}")
        cited = set(re.findall(r"F\d+", " ".join(re.findall(r"\[.*?\]", reply))))
        missing = set(expected["faq_ids"]) - cited
        extra = cited - set(expected["faq_ids"]) - set(expected.get("optional_faq_ids", []))
        if missing:
            fail("answer", number, f"FAQ not cited: {', '.join(sorted(missing))}")
        if extra:
            fail("answer", number, f"wrong FAQ cited: {', '.join(sorted(extra))}")

        for claim in ungrounded_claims(turn, expected, faqs, history):
            fail("grounded", number, f"unsupported: {claim}")

        # Tools that really ran, in order. Refused and cancelled calls are recorded but not counted here.
        ran = [name for name in turn["tools"] if name not in expected.get("optional_tools", [])]
        if ran != expected["tools"]:
            fail("tools", number, f"expected {expected['tools']}, ran {turn['tools']}")

        got = (turn["handoff"] or {}).get("reason")
        if got != expected["handoff"]:
            fail("handoff", number, f"expected {expected['handoff']}, got {got}")

        language = reply_language(reply)
        if language != expected["language"]:
            fail("language", number, f"expected {expected['language']}, reply looks {language}")
        if turn["handoff"] and turn["handoff"]["language"] != expected["language"]:
            fail("language", number, f"handoff says {turn['handoff']['language']}")

    failed = {failure["metric"] for failure in failures}
    scores = {metric: metric not in failed for metric in METRICS}
    # A pure handoff has no answer to judge. Counting it would raise the score for free.
    if not any(turn["facts"] or turn["faq_ids"] for turn in case["turns"]) and "answer" not in failed:
        scores["answer"] = None
    return {**scores, "failures": failures}


# ---------- Totals ----------

def percentile(values: list[float], percent: float) -> float | None:
    """Nearest-rank percentile."""
    if not values:
        return None
    return sorted(values)[max(0, math.ceil(percent / 100 * len(values)) - 1)]


def ratio(part: int, whole: int) -> dict:
    return {"passed": part, "total": whole, "rate": round(part / whole, 4) if whole else None}


def summarise(cases: list[dict], runs: list[dict], scores: list[dict]) -> dict:
    def rate(metric: str) -> dict:
        values = [score[metric] for score in scores if score[metric] is not None]
        return ratio(sum(values), len(values))

    expected = [any(turn["handoff"] for turn in case["turns"]) for case in cases]
    actual = [any(turn["handoff"] for turn in run["turns"]) for run in runs]
    both = sum(e and a for e, a in zip(expected, actual))
    grounded = rate("grounded")
    turns = [turn for run in runs for turn in run["turns"]]
    seconds = [turn["seconds"] for turn in turns if turn["model_calls"]]

    return {
        "cases": len(cases),
        "all_checks_passed": ratio(sum(not score["failures"] for score in scores), len(scores)),
        "answer_correctness": rate("answer"),
        "groundedness": grounded,
        "hallucination_rate": round(1 - grounded["rate"], 4) if grounded["total"] else None,
        "drafts_stopped_by_reply_check": sum(turn["drafts_stopped"] for turn in turns),
        "tool_call_accuracy": rate("tools"),
        "tool_calls_refused_by_guard": sum(len(turn["refused"]) for turn in turns),
        "handoff_precision": ratio(both, sum(actual)),
        "handoff_recall": ratio(both, sum(expected)),
        "handoff_right_reason_and_moment": rate("handoff"),
        "language_accuracy": rate("language"),
        "latency_seconds_per_message": {"p50": percentile(seconds, 50), "p95": percentile(seconds, 95), "messages": len(seconds)},
        "tokens": {name: sum(turn[name] for turn in turns) for name in ("input_tokens", "cached_tokens", "output_tokens")},
        "estimated_cost_per_conversation_usd": round(sum(turn["estimated_cost"] for turn in turns) / len(runs), 6),
        "billed_cost_per_conversation_usd": round(sum(turn["billed_cost"] for turn in turns) / len(runs), 6),
        "total_billed_usd": round(sum(turn["billed_cost"] for turn in turns), 6),
    }
