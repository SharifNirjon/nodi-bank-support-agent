import argparse
import json
import os
import re
from pathlib import Path

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI
from langgraph.types import Command

from graph import BANGLA_DIGITS, build_graph
from prompts import FAQ_RULES, SYSTEM_PROMPT, TOOL_RULES


def load_faqs() -> list[dict]:
    return json.loads(Path(__file__).with_name("faq.json").read_text(encoding="utf-8"))


def build_system_prompt(faqs: list[dict]) -> str:
    prompt = SYSTEM_PROMPT
    if faqs:
        prompt += FAQ_RULES
        for faq in faqs:
            prompt += f"[{faq['id']}] Q: {faq['question']}\nA: {faq['answer']}\n"
    return prompt + TOOL_RULES


def mask(text: str) -> str:
    """Hide every number of 6 or more digits (OTPs, account numbers)."""
    return re.sub(r"\d(?:[\s-]?\d){5,}", "******", text.translate(BANGLA_DIGITS))


def print_debug(node: str, update) -> None:
    if node == "__interrupt__":
        print("  [debug] guard: paused, waiting for confirmation")
        return
    update = update or {}
    details = []
    for message in update.get("messages", []):
        for call in getattr(message, "tool_calls", []):
            args = {k: "******" if k == "otp" else mask(v) for k, v in call["args"].items()}
            details.append(f"wants {call['name']} {args}")
        if message.type == "tool" and node == "guard":
            details.append(message.text)
    if node == "guard" and not details:
        details.append("allowed")
    if update.get("verified_account"):
        details.append("customer verified")
    if "failed_otp_count" in update:
        details.append(f"failed OTPs: {update['failed_otp_count']}, locked: {update['locked']}")
    print(f"  [debug] {node}:", "; ".join(details) or "done")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-system", action="store_true", help="chat without the system prompt")
    parser.add_argument("--no-faq", action="store_true", help="use the system prompt without the FAQ")
    parser.add_argument("--debug", action="store_true", help="print each node and tool, with numbers masked")
    args = parser.parse_args()

    load_dotenv()
    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        raise SystemExit("OPENROUTER_API_KEY is missing. Add it to .env")

    faqs = load_faqs()
    faq_ids = {faq["id"] for faq in faqs}
    system_prompt = None if args.no_system else build_system_prompt([] if args.no_faq else faqs)

    model = ChatOpenAI(model="openai/gpt-6-luna", base_url="https://openrouter.ai/api/v1", api_key=api_key)
    graph = build_graph(model, system_prompt)
    config = {"configurable": {"thread_id": "terminal"}}
    waiting_for_confirmation = False

    while True:
        user_input = input("You: ").strip()
        if user_input.lower() == "exit":
            break
        if not user_input:
            continue

        if waiting_for_confirmation:
            graph_input = Command(resume=user_input)
        else:
            graph_input = {"messages": [HumanMessage(user_input)]}

        waiting_for_confirmation = False
        for step in graph.stream(graph_input, config, stream_mode="updates"):
            for node, update in step.items():
                if args.debug:
                    print_debug(node, update)
                if node == "__interrupt__":
                    waiting_for_confirmation = True
                    reply = update[0].value
        if not waiting_for_confirmation:
            reply = graph.get_state(config).values["messages"][-1].text
        print("Bot:", reply)

        cited_ids = re.findall(r"F\d+", " ".join(re.findall(r"\[.*?\]", reply)))
        unknown_ids = sorted(set(cited_ids) - faq_ids)
        if unknown_ids:
            print("WARNING: cited IDs not in faq.json:", ", ".join(unknown_ids))


if __name__ == "__main__":
    main()
