import argparse
import json
import os
import re
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

from prompts import FAQ_RULES, SYSTEM_PROMPT

parser = argparse.ArgumentParser()
parser.add_argument("--no-system", action="store_true", help="chat without the system prompt")
parser.add_argument("--no-faq", action="store_true", help="use the system prompt without the FAQ")
args = parser.parse_args()

load_dotenv()
api_key = os.getenv("OPENROUTER_API_KEY")
if not api_key:
    raise SystemExit("OPENROUTER_API_KEY is missing. Add it to .env")

client = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=api_key)
faqs = json.loads(Path(__file__).with_name("faq.json").read_text(encoding="utf-8"))
faq_ids = {faq["id"] for faq in faqs}

system_prompt = SYSTEM_PROMPT
if not args.no_faq:
    system_prompt += FAQ_RULES
    for faq in faqs:
        system_prompt += f"[{faq['id']}] Q: {faq['question']}\nA: {faq['answer']}\n"

messages = []
if not args.no_system:
    messages.append({"role": "system", "content": system_prompt})

while True:
    user_input = input("You: ").strip()
    if user_input.lower() == "exit":
        break
    if not user_input:
        continue

    messages.append({"role": "user", "content": user_input})
    response = client.chat.completions.create(
        model="openai/gpt-6-luna",
        messages=messages,
    )
    reply = response.choices[0].message.content
    messages.append({"role": "assistant", "content": reply})
    print("Bot:", reply)

    cited_ids = re.findall(r"F\d+", " ".join(re.findall(r"\[.*?\]", reply)))
    unknown_ids = sorted(set(cited_ids) - faq_ids)
    if unknown_ids:
        print("WARNING: cited IDs not in faq.json:", ", ".join(unknown_ids))
