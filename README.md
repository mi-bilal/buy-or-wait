# Buy or Wait?

My solution to the **Buy or Wait?** challenge from HackerRank Orchestrate, September 2026 (final rank #423 of 3,062).

Website: https://mi-bilal.github.io/buy-or-wait/

Given a person's money history, their messages and receipt images, and a purchase they want to make, the program answers one question: **can they safely pay now, and if not, what should they do instead?**

For every request it returns how much is safe to pay today, whether to pay in full, pay partly, use an installment plan or wait, the earliest date a full payment becomes safe, any spending that would have to change, and a plain-language reason.

## The idea

A balance today says little. What matters is the balance on the **weakest day** of the next 90 days. So the program:

1. Reads the history and works out which bills and incomes repeat.
2. Builds a day-by-day balance forecast for 90 days.
3. Calls a payment safe only if the balance never drops below the minimum the person wants to keep. Ending exactly on the minimum is allowed.
4. Tries every allowed plan (full, partial, installments, wait) and picks the best by the challenge's ranking: no spending changes first, then lower total cost, earlier first payment, fewer payments.
5. Re-simulates the chosen plan with separate code before writing it.

Messages and images can change the forecast (a bill confirmed, a payment delayed, a new one-off income). A language model only extracts small, checkable facts from them. It never decides money. Every amount, date and percentage it returns must appear literally in the source text, and text that tries to give the program instructions is ignored. Without an API key the program falls back to a keyword reader, so it still runs fully offline.

## What is in here

| Part | What it does |
| --- | --- |
| `code/buy_or_wait/loaders.py`, `models.py` | Strict loading and validation of every CSV and image path. Money is `Decimal` only. |
| `code/buy_or_wait/recurrence.py` | Finds monthly and short-cycle repeating bills, and salary, from history. |
| `code/buy_or_wait/engine.py` | The 90-day forecast, the safe amount, the earliest safe date and plan selection. |
| `code/buy_or_wait/evidence.py`, `groq_client.py`, `prompts.py` | Fact extraction from messages and images with the guards described above, plus the offline reader. |
| `code/buy_or_wait/image_arithmetic.py` | Checks the numbers read from receipts (net vs gross, total vs change, before vs after the due date). |
| `code/buy_or_wait/validation.py` | Independent re-check of every output row. |
| `code/buy_or_wait/pipeline.py` | The seven-step workflow with saved checkpoints, so a run can resume or be replayed exactly. |
| `code/evaluation/` | Scores the program against the 25 solved samples. |
| `code/tests/` | 215 tests, including metamorphic tests (change the input in a way the answer must not notice). |
| `dataset/`, `problem_statement.md` | The challenge data and statement, as provided. |
| `output.csv` | The file I submitted: one row for each of the 250 requests. |

## Run it

Python 3.11 or newer.

```bash
python -m venv .venv
.venv/bin/python -m pip install -r code/requirements.txt      # Windows: .venv\Scripts\python.exe

python code/main.py preflight --dataset-dir dataset            # check the data
python code/main.py run --dataset-dir dataset --output output.csv
python code/evaluation/main.py samples --dataset-dir dataset   # score on the 25 samples
```

To let a model read messages and images, put `GROQ_API_KEY=<your key>` in a file called `.env` in the repository root. That file is git-ignored; `code/.env.example` shows the variable name only. With no key, the run is offline and says so.

Other commands: `replay`, `inspect --request-id <id>`, `validate`, `package`. Run `python code/main.py --help`.

## Tests and checks

```bash
cd code
python -m pytest
python -m ruff check .
python -m mypy buy_or_wait
```

## How it went

- The submitted run was fully offline: the keyword reader handled messages, and the 16 receipt images were not read.
- On the 25 solved samples that run chose the right payment method on 20 and the right status on 19. The exact safe amount matched on 1 and landed within 5% on 9.
- Since the submission I split the 238-line `build_forecast` into small named steps (a gate class plus four helpers). All 215 tests, and every one of the 550 decisions (275 requests, two averaging policies), came out identical before and after.
- The challenge data and statement belong to HackerRank.
