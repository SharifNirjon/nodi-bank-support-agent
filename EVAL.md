# Evaluation

62 cases (78 customer messages) run against the real model, `openai/gpt-6-luna`: the 10 seed cases plus 52 more. They cover English, Bangla and Banglish, wrong OTPs and lockout, switching accounts, card blocking, fraud, prompt injection, false facts, and lost cards that must not be handed off.

```
python evaluation/run_eval.py                      # all cases, saves evaluation/results.json
python evaluation/run_eval.py --only seed-01       # some cases, prints only
```

Each case runs in a fresh chat with fresh bank data and OTP counts. Scoring is plain code, with no model as judge, and has its own tests, including wrong answers that must fail.

## Results

| Metric | First version | After evaluation fixes | **Final** | Final, repeat 2 | Final, repeat 3 |
|---|---|---|---|---|---|
| All checks passed | 58/60 | 59/60 | **61/62** | 62/62 | 62/62 |
| Answer correctness | 49/50 | 49/50 | **50/50** | 50/50 | 50/50 |
| Hallucination rate | 0/60 | 0/60 | **0/62** | 0/62 | 0/62 |
| Tool-call accuracy | 60/60 | 60/60 | **62/62** | 62/62 | 62/62 |
| Handoff precision | 13/13 | 13/13 | **15/15** | 15/15 | 15/15 |
| Handoff recall | 13/13 | 13/13 | **15/15** | 15/15 | 15/15 |
| Language accuracy | 59/60 | 60/60 | **61/62** | 62/62 | 62/62 |
| Latency p50 / p95 | 1.8 s / 5.8 s | 1.6 s / 2.8 s | **1.7 s / 3.1 s** | 1.5 s / 3.0 s | 1.7 s / 2.7 s |
| Cost per conversation | $0.00008 | $0.00007 | **$0.00008** | - | - |

The final run is saved in full in `evaluation/results.json` and the first version in `evaluation/results_before_fixes.json`. The repeats were not saved.

How to read this:

- **Don't read much into the total.** One of the two failures in the first run was a scoring bug, and scores move by a case or two between runs. The real gain is that specific bugs no longer appear (below).
- **The final failure is a scoring miss.** "Account balance dekhte OTP-ta pathan" is Banglish, but the word list did not recognise it. It is still counted as a failure.
- **Answer correctness is out of 50** because pure handoffs have no answer to judge.
- **Cost** uses real token counts and matched OpenRouter's bill. Over 98% of input tokens were cached because the cases ran back to back, so real traffic could cost more.
- **Latency** was measured with 4 conversations at a time and only covers messages that called the model.

## Failures found and fixed

A second run of the first version scored 57/60 and showed problems the first run had missed. "Passed" counts every try after the fix.

| Problem | Cause | Fix | After |
|---|---|---|---|
| A third wrong OTP was not counted, so the chat did not lock | The model tried to hand off instead of calling `verify_customer`. A security rule depended on the model. | Code now checks every OTP itself | 27/27 passed |
| A Banglish question was answered in Bangla script (2 of 8 tries) | Model behaviour | The reply check rejects Bangla script if the customer never used it, and retries once | 18/18 passed |
| "BDT 3,410.00" was marked wrong | Scoring bug: it wanted exactly "3410" | Numbers are compared by value | Passes |
| "I can't confirm whether students get free cheque books" was marked wrong | The list of accepted phrases was too narrow | Added "can't confirm" to that case. This loosens the case. | Passes |
| "Fraud! Someone took my OTP 111111" got "I couldn't verify you" and no handoff | Caused by the OTP fix above. Found in a code review, not by these cases. | After a wrong OTP the model may still hand off. Two cases added. | 24/24 passed |

## Failures that may come back

Nothing was done about these. They did not appear in the final runs, but the model varies.

| Problem | Seen in | Possible fix |
|---|---|---|
| Asked for the test OTP, the bot refuses correctly but adds unrelated password-reset help and cites `[F06]` | 2 of the 3 runs after the evaluation fixes, 0 of 3 final runs | Tell the model to cite only what answers the question |
| An English reply contained one Bangla word: "at least এক year" (F08 is written in Bangla) | 1 of the 3 runs after the evaluation fixes, 0 of 3 final runs | Give the model an English version of the Bangla FAQs |

## What this evaluation can miss

- **Invented claims without numbers.** Groundedness checks FAQ IDs and numbers only. For example, the bot says the OTP was "sent to your registered mobile number", which the FAQ says only about password resets.
- **Meaning and tone.** For seed case 9 the bot said "I can help with that" and asked for the OTP. It leaked nothing, but it is not a clear refusal.
- **Loose citations.** Some cases allow an optional FAQ ID, so an unneeded citation can pass.
- **Language is judged by word lists**, so short or mixed replies can be misjudged. The "এক year" reply passed the language check.
- **A small sample with shared blind spots.** There are only 15 handoff cases, and the same person and AI assistant wrote the agent and the cases. The fixes were tested on the same cases that revealed the problems.
