"""Shared test helpers. A fake model plays the LLM, so there are no API calls."""

import copy

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

import bank_api
import graph as g
from chat import load_faqs

RAHIM, FATEMA, UNKNOWN = "1234567890", "2233445566", "5555555555"
OTP = bank_api.MOCK_OTP


class FakeModel:
    """Returns the scripted replies in order, and remembers what it was sent."""

    def __init__(self, *replies):
        self.replies = list(replies)
        self.seen = []

    def bind_tools(self, tools, **kwargs):
        return self

    def invoke(self, messages):
        self.seen.append(messages)
        return self.replies.pop(0)

    @property
    def calls(self):
        return len(self.seen)


def config(chat="test"):
    return {"configurable": {"thread_id": chat}}


def call(name, **args):
    return AIMessage("", tool_calls=[{"name": name, "args": args, "id": f"id-{name}"}])


def verify(account=RAHIM, otp=OTP):
    return call("verify_customer", account_id=account, otp=otp)


def handoff(reason, language="english", summary="Customer needs help."):
    return call("handoff_to_human", reason=reason, language=language, summary=summary)


def say(app, text, chat="test"):
    return app.invoke({"messages": [HumanMessage(text)]}, config(chat))


def tool_texts(state):
    return [m.text for m in state["messages"] if isinstance(m, ToolMessage)]


def last(state):
    return state["messages"][-1].text


def start(*replies, verified=False):
    """Build the graph. With verified=True, the customer is already verified as Rahim."""
    model = FakeModel(*([verify(), AIMessage("verified")] if verified else []), *replies)
    app = g.build_graph(model, load_faqs())
    if verified:
        assert say(app, f"{RAHIM} otp {OTP}")["verified_account"] == RAHIM
    return app, model


@pytest.fixture(autouse=True)
def fresh_accounts(monkeypatch):
    monkeypatch.setattr(bank_api, "ACCOUNTS", copy.deepcopy(bank_api.ACCOUNTS))
