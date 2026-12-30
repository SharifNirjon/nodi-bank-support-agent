# Nodi Bank support agent

A command-line support agent for a fictional bank. It answers in English, Bangla and Banglish, checks accounts after OTP verification, blocks cards, and hands over to a human when it should.

## Run it

Needs Python 3.11+ and an [OpenRouter](https://openrouter.ai) API key.

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
python chat.py
```

Put your key in `.env` before the last command. On macOS or Linux, use `source .venv/bin/activate` and `cp`.

Things to try (the mock OTP is `482916`):

- `What is the daily NPSB transfer limit?`
- `amar card hariye geche, ki korbo?`
- `What is my balance? Account 1234567890, OTP 482916`
- `I want to talk to a real person.`

`python chat.py --debug` shows each step. Type `new` for a new chat and `exit` to quit.

```
python -m pytest -q              # tests, no API calls
python evaluation/run_eval.py    # evaluation, real model, under 1 US cent
```

## How it works

```mermaid
flowchart LR
    customer([Customer]) --> agent
    agent -- wants a tool --> guard
    guard -- allowed --> tools
    guard -- refused --> agent
    tools --> agent
    agent -- writes a reply --> check
    check -- unsupported --> agent
    check -- ok --> reply([Reply])
```

- **agent** calls the model with the rules and all 15 FAQs.
- **guard** decides whether a tool may run: verified customer, own account only, a clear "yes" before blocking a card.
- **tools** runs the mock bank API or creates the handoff.
- **check** rejects replies with FAQ IDs, rates, fees or balances that aren't in the FAQs or tool results.

| File | What it holds |
|---|---|
| `graph.py` | The graph, tools and security rules |
| `guardrails.py` | Text checks: OTPs, language, masking, numbers |
| `prompts.py`, `messages.py` | Model instructions and fixed replies |
| `bank_api.py`, `faq.json` | Mock bank and FAQs |
| `evaluation/`, `tests/` | 62 evaluation cases and 189 tests |

## Key decisions

- **Security lives in code, not in the prompt.** The model can ask for a tool, but only code can allow it.
- **All FAQs go in the prompt.** 15 entries fit easily, so there is no vector database. Hundreds would need search.
- **A hand-built LangGraph** instead of a ready-made agent. It is more code, but every step is visible and testable.
- **One account per chat.** Safer and simpler, but customers with two accounts need two chats.
- **A small, cheap model** (`openai/gpt-6-luna`). It costs about $0.0001 per test chat.

## Results

61 of 62 cases passed every check, with no unsupported numbers or FAQ IDs, and all 15 handoffs were correct. Two repeat runs passed all 62. Details, failures and blind spots are in [EVAL.md](EVAL.md).

## Known limitations

- The reply check only covers numbers and FAQ IDs. It misses invented claims without numbers, and real numbers used for the wrong product.
- The model decides what counts as a complaint or fraud, so it can miss one.
- Anyone can lock another customer's account with three wrong OTPs.
- Chats and OTP counts are kept in memory and are lost on exit.
- If the AI service is down, the bot can only apologise. There is no second model.

**Next:** fall back to a second model, store chats in a database, check claims as well as numbers, and test with real customer messages.

## Use of AI

I used **Claude Code** to write most of the code, tests, evaluation and documentation, and its **Ponytail** plugin to review the code.

- **My part:** I set the requirements and security rules for each step, built the agent one layer at a time, ran and compared the layers, and chose which fixes to make.
- **Checking the AI's work:** 189 tests, plus evaluation with the real model, run more than once.
- **Where the AI was wrong:** it called the OTP lock fixed, but a repeat evaluation showed it could still fail. Its next fix then blocked some fraud reports from reaching a human, which the Ponytail review caught. Both are now fixed and tested.
