"""Runs every case in cases.json against the real model and scores it.

python evaluation/run_eval.py                      all cases, saves evaluation/results.json
python evaluation/run_eval.py --only seed-01 ...   some cases, prints only
"""

import argparse
import copy
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent))

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_openai import ChatOpenAI
from langgraph.types import Command

import bank_api
from chat import build_system_prompt, load_faqs
from evaluation.scoring import score_case, summarise
from graph import build_graph
from guardrails import mask

MODEL = "openai/gpt-6-luna"  # keep the same as chat.py
# OpenRouter price in USD per token, read on 2026-12-30.
PRICE = {"input": 0.10e-6, "cache_read": 0.01e-6, "cache_write": 0.125e-6, "output": 0.50e-6}
WORKERS = 4
FRESH_ACCOUNTS = copy.deepcopy(bank_api.ACCOUNTS)


class CountingModel:
    """Wraps the real model and records the tokens and cost of each call."""

    def __init__(self, model):
        self.model = model
        self.usage = []

    def bind_tools(self, tools, **kwargs):
        self.model = self.model.bind_tools(tools, **kwargs)
        return self

    def invoke(self, messages):
        response = self.model.invoke(messages)
        self.usage.append(read_usage(response))
        return response


def read_usage(response) -> dict:
    usage = response.usage_metadata
    details = usage.get("input_token_details", {})
    read, write = details.get("cache_read") or 0, details.get("cache_creation") or 0
    cost = (
        (usage["input_tokens"] - read - write) * PRICE["input"]
        + read * PRICE["cache_read"]
        + write * PRICE["cache_write"]
        + usage["output_tokens"] * PRICE["output"]
    )
    return {
        "input_tokens": usage["input_tokens"],
        "cached_tokens": read,
        "output_tokens": usage["output_tokens"],
        "estimated_cost": cost,
        "billed_cost": response.response_metadata.get("token_usage", {}).get("cost") or 0,
    }


def record_turn(state: dict, seen: set) -> dict:
    """Describe what the graph added since the last customer message."""
    new = [message for message in state["messages"] if message.id not in seen]
    tool_names = {
        call["id"]: call["name"]
        for message in state["messages"] if isinstance(message, AIMessage)
        for call in message.tool_calls
    }
    turn = {"tools": [], "refused": [], "tool_results": []}
    for message in new:
        if isinstance(message, ToolMessage):
            name = tool_names[message.tool_call_id]
            if message.text.startswith(("Refused", "Cancelled")):
                turn["refused"].append(f"{name}: {message.text}")
            elif name != "handoff_to_human":  # scored on its own
                turn["tools"].append(name)
                turn["tool_results"].append(message.text)
    turn["drafts_stopped"] = sum(isinstance(message, SystemMessage) for message in new)
    seen |= {message.id for message in new}
    return turn


def run_case(case: dict, model, faqs: list[dict]) -> dict:
    """Run one case in a fresh chat, with fresh bank data and OTP counts."""
    bank_api.ACCOUNTS = copy.deepcopy(FRESH_ACCOUNTS)
    counter = CountingModel(model)
    graph = build_graph(counter, faqs, build_system_prompt(faqs))  # a new graph has new OTP counts
    config = {"configurable": {"thread_id": case["id"]}}
    run = {"id": case["id"], "turns": [], "error": None}
    seen, waiting = set(), False

    for expected in case["turns"]:
        counter.usage = []
        graph_input = Command(resume=expected["say"]) if waiting else {"messages": [HumanMessage(expected["say"])]}
        started = time.perf_counter()
        try:
            state = graph.invoke(graph_input, config)
        except Exception as error:  # record it as a failed case and carry on
            run["error"] = f"{type(error).__name__}: {error}"[:300]
            break
        seconds = round(time.perf_counter() - started, 3)

        waiting = bool(state.get("__interrupt__"))
        run["turns"].append({
            "say": expected["say"],
            "reply": state["__interrupt__"][0].value if waiting else state["messages"][-1].text,
            "handoff": state.get("handoff"),
            **record_turn(state, seen),
            "seconds": seconds,
            "model_calls": len(counter.usage),
            **{key: sum(usage[key] for usage in counter.usage)
               for key in ("input_tokens", "cached_tokens", "output_tokens", "estimated_cost", "billed_cost")},
        })
        if state.get("handoff"):
            break  # chat.py ends the chat here
    return run


def run_real_case(case: dict) -> dict:
    load_dotenv(HERE.parent / ".env")
    model = ChatOpenAI(
        model=MODEL, base_url="https://openrouter.ai/api/v1", api_key=os.environ["OPENROUTER_API_KEY"], timeout=60,
    )
    return run_case(case, model, load_faqs())


def mask_all(value):
    """Mask account numbers and OTPs in every string, however deeply nested."""
    if isinstance(value, str):
        return mask(value)
    if isinstance(value, list):
        return [mask_all(item) for item in value]
    if isinstance(value, dict):
        return {key: mask_all(item) for key, item in value.items()}
    return value


def print_report(summary: dict, cases: list[dict], runs: list[dict], scores: list[dict], show_all: bool) -> None:
    for case, run, score in zip(cases, runs, scores):
        if not show_all and not score["failures"]:
            continue
        print(f"\n{'FAIL' if score['failures'] else 'PASS'}  {case['id']}")
        for turn in run["turns"]:
            print("  Customer:", mask(turn["say"]))
            print("  Bot:     ", mask(turn["reply"]).replace("\n", "\n            "))
            print("  Tools:   ", turn["tools"], "| refused:", mask_all(turn["refused"]), "| handoff:", mask_all(turn["handoff"]))
        for failure in score["failures"]:
            print(f"  -> {failure['metric']} (message {failure['message']}): {mask(failure['reason'])}")
    print("\n" + json.dumps(summary, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", nargs="+", metavar="ID", help="run only these cases and don't save")
    args = parser.parse_args()

    cases = json.loads((HERE / "cases.json").read_text(encoding="utf-8"))
    if args.only:
        unknown = set(args.only) - {case["id"] for case in cases}
        if unknown:
            raise SystemExit(f"Unknown case IDs: {', '.join(sorted(unknown))}")
        cases = [case for case in cases if case["id"] in args.only]

    # Separate processes, because the bank data is a module-level variable.
    with ProcessPoolExecutor(WORKERS) as pool:
        runs = list(pool.map(run_real_case, cases))
    faqs = load_faqs()
    scores = [score_case(case, run, faqs) for case, run in zip(cases, runs)]
    summary = summarise(cases, runs, scores)
    print_report(summary, cases, runs, scores, show_all=bool(args.only))

    if not args.only:
        results = {
            "model": MODEL,
            "run_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "workers": WORKERS,
            "summary": summary,
            "cases": [
                {"id": case["id"], "category": case["category"], "scores": score, "turns": run["turns"], "error": run["error"]}
                for case, run, score in zip(cases, runs, scores)
            ],
        }
        path = HERE / "results.json"
        path.write_text(json.dumps(mask_all(results), ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
        print(f"\nSaved {path}")


if __name__ == "__main__":
    main()
