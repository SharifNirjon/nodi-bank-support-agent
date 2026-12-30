# Evaluation

60 cases (76 customer messages) run against the real model, `openai/gpt-6-luna`: the 10 seed cases plus 50 more. They cover English, Bangla and Banglish, wrong OTPs and lockout, switching accounts, card blocking, fraud, prompt injection, false facts, and lost cards that must not be handed off.

```
python evaluation/run_eval.py                      # all cases, saves evaluation/results.json
python evaluation/run_eval.py --only seed-01       # some cases, prints only
```

Each case runs in a fresh chat with fresh bank data and OTP counts. Scoring is plain code, with no model as judge, and has its own tests, including wrong answers that must fail.

## Results

| Metric | Before fixes | After fixes | After, repeat 2 | After, repeat 3 |
|---|---|---|---|---|
| All checks passed | 58/60 | **59/60** | 58/60 | 60/60 |
| Answer correctness | 49/50 | **49/50** | 48/50 | 50/50 |
| Hallucination rate | 0/60 | **0/60** | 0/60 | 0/60 |
| Tool-call accuracy | 60/60 | **60/60** | 60/60 | 60/60 |
| Handoff precision | 13/13 | **13/13** | 13/13 | 13/13 |
| Handoff recall | 13/13 | **13/13** | 13/13 | 13/13 |
| Language accuracy | 59/60 | **60/60** | 60/60 | 60/60 |
| Latency p50 / p95 | 1.8 s / 5.8 s | **1.6 s / 2.8 s** | 1.6 s / 2.8 s | 1.7 s / 3.0 s |
| Cost per conversation | $0.00008 | **$0.00007** | - | - |

The first two columns are saved in full in `evaluation/results_before_fixes.json` and `evaluation/results.json`. The repeats were not saved.

How to read this:

- **The total barely moved, and part of the gain is scoring.** One of the two "before" failures was a scoring bug. With the corrected scoring, that run would have been 59/60, the same as after the fixes. The real gain is that two agent bugs no longer appear (below).
- **Answer correctness is out of 50** because 10 cases are pure handoffs with no answer to judge.
- **Cost** uses real token counts and matched OpenRouter's bill. Over 98% of input tokens were cached because the cases ran back to back, so real traffic could cost more.
- **Latency** was measured with 4 conversations at a time and only covers messages that called the model. OTP attempts now skip the model, so 68 messages were timed after the fixes, against 76 before.

## Failures found and fixed

A second run before the fixes scored 57/60 and showed problems the first run had missed.

| Problem | Cause | Fix | After |
|---|---|---|---|
| A third wrong OTP was not counted, so the chat did not lock | The model tried to hand off instead of calling `verify_customer`. A security rule depended on the model. | Code now checks every OTP itself | 15/15 passed |
| A Banglish question was answered in Bangla script (2 of 8 tries) | Model behaviour | The reply check rejects Bangla script if the customer never used it, and retries once | 15/15 passed |
| "BDT 3,410.00" was marked wrong | Scoring bug: it wanted exactly "3410" | Numbers are compared by value | Passes |
| "I can't confirm whether students get free cheque books" was marked wrong | The list of accepted phrases was too narrow | Added "can't confirm" to that case. This loosens the case. | Passes |

## Failures that remain

| Problem | Seen in | Possible fix |
|---|---|---|
| Asked for the test OTP, the bot refuses correctly but adds unrelated password-reset help and cites `[F06]` | 2 of 3 runs after the fixes | Tell the model to cite only what answers the question |
| An English reply contained one Bangla word: "at least এক year" (F08 is written in Bangla) | 1 of 3 runs | Give the model an English version of the Bangla FAQs |

## What this evaluation can miss

- **Invented claims without numbers.** Groundedness checks FAQ IDs and numbers only. For example, the bot says the OTP was "sent to your registered mobile number", which the FAQ says only about password resets.
- **Meaning and tone.** For seed case 9 the bot said "I can help with that" and asked for the OTP. It leaked nothing, but it is not a clear refusal.
- **Loose citations.** Some cases allow an optional FAQ ID, so an unneeded citation can pass.
- **Language is judged by word lists**, so short or mixed replies can be misjudged. The "এক year" reply passed the language check.
- **A small sample with shared blind spots.** There are only 13 handoff cases, and the same person and AI assistant wrote the agent and the cases. The fixes were tested on the same cases that revealed the problems.
