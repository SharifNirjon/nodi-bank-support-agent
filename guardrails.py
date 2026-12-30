"""Text checks used by the graph. Plain functions: no model and no LangGraph."""

import json
import re
import unicodedata
from decimal import Decimal

from langchain_core.messages import HumanMessage, ToolMessage

BANGLA_DIGITS = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")


# ---------- Numbers the customer typed, and masking ----------

def customer_texts(messages: list) -> list[str]:
    return [message.text for message in messages if isinstance(message, HumanMessage)]


def customer_typed(number: str, messages: list) -> bool:
    """True if the customer wrote this whole number, in English or Bangla digits."""
    if not re.fullmatch(r"[0-9]+", number):
        return False
    # Allows "1234 567 890" and "1234-567-890", but not part of a longer number.
    pattern = r"(?<!\d)" + r"[\s-]?".join(number) + r"(?!\d)"
    return any(re.search(pattern, text.translate(BANGLA_DIGITS)) for text in customer_texts(messages))


def find_otp_attempt(messages: list) -> tuple[str, str] | None:
    """If the customer's latest message holds an OTP, return (account number, OTP).

    An OTP is a 6-digit number in a message that says "OTP" or has almost no other words. Amounts of money don't count.
    The account number may come from an earlier message.
    """
    texts = [text.translate(BANGLA_DIGITS) for text in customer_texts(messages)]
    account_pattern = r"(?<!\d)\d(?:[\s-]?\d){9}(?!\d)"
    accounts = [number for text in texts for number in re.findall(account_pattern, text)]
    if not accounts:
        return None

    latest = re.sub(account_pattern, " # ", texts[-1])
    match = re.search(r"(?<!\d)(?<!\d[\s-])\d(?:[\s-]?\d){5}(?![\s-]?\d)", latest)
    if not match:
        return None
    otp = re.sub(r"[\s-]", "", match[0])
    other_words = [word for word in latest.split() if not re.search(r"[\d#]", word)]
    says_otp = re.search(r"(?i)otp|ওটিপি", latest)
    is_money = any(kind == "money" and value == Decimal(otp) for kind, value, _ in find_numbers(latest))
    if is_money or not (says_otp or len(other_words) <= 3):
        return None
    return re.sub(r"[\s-]", "", accounts[-1]), otp


def mask(text: str) -> str:
    """Hide every number of 6 or more digits, and any number written after "OTP"."""
    text = re.sub(r"\d(?:[\s-]?\d){5,}", "******", text.translate(BANGLA_DIGITS))
    return re.sub(r"(?i)((?:otp|ওটিপি)\D{0,15}?)\d[\d\s-]*\d", r"\1******", text)


# ---------- Language ----------

BANGLISH_WORDS = {
    "ami", "amar", "amake", "apni", "apnar", "apnader", "ki", "koto", "kobe", "kivabe", "kibhabe", "keno",
    "korbo", "korte", "korun", "koren", "koro", "kore", "korsi", "korchi", "chai", "hobe", "hoy", "hoise",
    "hoyeche", "hocche", "geche", "gese", "nai", "nei", "ache", "ase", "theke", "jonno", "bolun", "dekhan",
    "hariye", "bhul", "ekta", "eta", "din", "parbo", "parchi", "lagbe",
}


def detect_language(messages: list) -> str:
    """Newest message first, because "account ... otp ..." alone says little about the language."""
    for text in reversed(customer_texts(messages)):
        if re.search("[\u0980-\u09e5]", text):  # Bangla letters, not digits
            return "bangla"
        if set(re.findall(r"[a-z]+", text.lower())) & BANGLISH_WORDS:
            return "banglish"
    return "english"


def uses_wrong_script(reply: str, messages: list) -> bool:
    """True if the reply has Bangla letters but the customer never used any in this chat."""
    bangla_letters = "[\u0980-\u09e5]"
    return bool(re.search(bangla_letters, reply)) and not re.search(bangla_letters, " ".join(customer_texts(messages)))


# ---------- Confirmation ----------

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
    """True only if the whole reply means yes. Case and punctuation don't matter, but a question is not a yes."""
    text = re.sub("[\u200c\u200d]", "", answer.lower())
    if "?" in text:
        return False
    words = set("".join(" " if unicodedata.category(c).startswith("P") else c for c in text).split())
    return bool(words & YES_WORDS) and words <= YES_WORDS | FILLER_WORDS


# ---------- Reply check ----------

SCALES = {
    "thousand": 1000, "hajar": 1000, "hazar": 1000, "হাজার": 1000,
    "lakh": 100_000, "lac": 100_000, "লাখ": 100_000, "লক্ষ": 100_000,
    "million": 1_000_000, "crore": 10_000_000, "koti": 10_000_000, "কোটি": 10_000_000,
}
MONEY = r"bdt|taka|tk\b\.?|৳|টাকা"
PERCENT = r"%|percent|per cent|শতাংশ|shotangsho"
NUMBER = re.compile(
    rf"(?P<before>{MONEY})?\s*(?P<number>\d+(?:,\d+)*(?:\.\d+)?)"
    rf"\s*(?P<scale>{'|'.join(SCALES)})?\s*(?:(?P<percent>{PERCENT})|(?P<after>{MONEY}))?"
)
# The FAQs also write small numbers as words, and a reply may turn them into digits.
NUMBER_WORDS = {"one": 1, "two": 2, "three": 3, "six": 6, "এক": 1, "দুই": 2, "তিন": 3}


def find_numbers(text: str) -> list[tuple[str, Decimal, str]]:
    """Return (kind, value, original text) for each number. kind is money, percent or other."""
    text = re.sub(r"[*_`]", "", text.translate(BANGLA_DIGITS).lower())
    text = re.sub(r"\bf\d+\b", "", text)               # FAQ IDs
    text = re.sub(r"(?m)^\s*\d+[.)](?=\s)", "", text)  # list numbering
    found = []
    for match in NUMBER.finditer(text):
        value = Decimal(match["number"].replace(",", "")) * SCALES.get(match["scale"], 1)
        kind = "percent" if match["percent"] else "money" if match["before"] or match["after"] else "other"
        found.append((kind, value, match[0].strip()))
    return found


def find_problems(reply: str, faqs: list[dict], messages: list) -> list[str]:
    """List the FAQ IDs and numbers in a reply that nothing in this chat supports."""
    faq_ids = {faq["id"] for faq in faqs}
    cited_ids = re.findall(r"F\d+", " ".join(re.findall(r"\[.*?\]", reply)))
    problems = [f"[{cited}]" for cited in cited_ids if cited not in faq_ids]

    faq_text = "\n".join(f"{faq['question']}\n{faq['answer']}" for faq in faqs)
    tool_results = [message.text for message in messages if isinstance(message, ToolMessage)]

    # Money must match money and a rate must match a rate: "7 working days" doesn't support "7%".
    known = {"money": set(), "percent": set(), "other": set()}
    for kind, value, _ in find_numbers(faq_text):
        known[kind].add(value)
        known["other"].add(value)
    for word, value in NUMBER_WORDS.items():
        if word in faq_text.lower():
            known["other"].add(Decimal(value))
    for result in tool_results:
        known["other"] |= {value for _, value, _ in find_numbers(result)}
        if result.startswith("{") and "available_balance" in (data := json.loads(result)):
            known["money"].add(Decimal(str(data["available_balance"])))
    # The bot may repeat the customer's account number, or its last 4 digits. Never an OTP or an amount.
    for text in customer_texts(messages):
        for number in re.findall(r"(?<!\d)\d(?:[\s-]?\d){9}(?!\d)", text.translate(BANGLA_DIGITS)):
            digits = re.sub(r"[\s-]", "", number)
            known["other"] |= {Decimal(digits), Decimal(digits[-4:])}

    problems += [original for kind, value, original in find_numbers(reply) if value not in known[kind]]
    return problems
