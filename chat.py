import argparse
import json
import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI
from langgraph.types import Command
from openai import AuthenticationError, OpenAIError

from graph import build_graph
from guardrails import mask
from prompts import FAQ_RULES, HANDOFF_RULES, SYSTEM_PROMPT, TOOL_RULES


MODEL = "openai/gpt-6-luna"


def build_model() -> ChatOpenAI:
    load_dotenv()
    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        raise SystemExit("OPENROUTER_API_KEY is missing. Add it to .env")
    return ChatOpenAI(model=MODEL, base_url="https://openrouter.ai/api/v1", api_key=api_key, timeout=30)


def load_faqs() -> list[dict]:
    return json.loads(Path(__file__).with_name("faq.json").read_text(encoding="utf-8"))


def build_system_prompt(faqs: list[dict]) -> str:
    prompt = SYSTEM_PROMPT
    if faqs:
        prompt += FAQ_RULES
        for faq in faqs:
            prompt += f"[{faq['id']}] Q: {faq['question']}\nA: {faq['answer']}\n"
    return prompt + TOOL_RULES + HANDOFF_RULES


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
        if (message.type == "tool" and node == "guard") or message.type == "system":
            details.append(mask(message.text))
        if message.type == "ai" and node == "check":
            details.append("still unsupported, using the fixed reply")
    if node in ("guard", "check") and not details:
        details.append("allowed")
    if update.get("verified_account"):
        details.append("customer verified")
    if "failed_otp_count" in update:
        details.append(f"failed OTPs in this chat: {update['failed_otp_count']}")
    if update.get("locked"):
        details.append("locked")
    if update.get("handoff"):
        details.append("handoff created")
    print(f"  [debug] {node}:", "; ".join(details) or "done")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-system", action="store_true", help="chat without the system prompt")
    parser.add_argument("--no-faq", action="store_true", help="use the system prompt without the FAQ")
    parser.add_argument("--debug", action="store_true", help="print each node and tool, with numbers masked")
    args = parser.parse_args()

    faqs = load_faqs()
    system_prompt = None if args.no_system else build_system_prompt([] if args.no_faq else faqs)
    graph = build_graph(build_model(), faqs, system_prompt)

    chat_number = 1
    waiting_for_confirmation = False
    print('Type "new" to start a new chat, or "exit" to quit.')

    while True:
        user_input = input("You: ").strip()
        if user_input.lower() == "exit":
            break
        if user_input.lower() == "new":
            chat_number += 1
            waiting_for_confirmation = False
            print("--- New chat ---")
            continue
        if not user_input:
            continue

        config = {"configurable": {"thread_id": f"chat-{chat_number}"}}
        if waiting_for_confirmation:
            graph_input = Command(resume=user_input)
        else:
            graph_input = {"messages": [HumanMessage(user_input)]}

        waiting_for_confirmation = False
        try:
            for step in graph.stream(graph_input, config, stream_mode="updates"):
                for node, update in step.items():
                    if args.debug:
                        print_debug(node, update)
                    if node == "__interrupt__":
                        waiting_for_confirmation = True
                        print("Bot:", update[0].value)
        except AuthenticationError:
            raise SystemExit("OpenRouter rejected your API key. Check OPENROUTER_API_KEY in .env")
        except OpenAIError as error:
            print(f"Bot: Sorry, I can't reach the AI service right now ({type(error).__name__}). Please try again.")
            continue
        if waiting_for_confirmation:
            continue

        state = graph.get_state(config).values
        print("Bot:", state["messages"][-1].text)
        if state.get("handoff"):
            print(json.dumps(state["handoff"], ensure_ascii=False, indent=2))
            print("--- Chat ended. Your next message starts a new chat ---")
            chat_number += 1


if __name__ == "__main__":
    main()
