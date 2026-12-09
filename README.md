<img src="assets/certificate.png" alt="HackerRank Orchestrate certificate, September 2026 edition. Final rank #423 of 3,062." width="100%">

# Buy or Wait?

Buy or Wait? is my entry for HackerRank Orchestrate in September 2026, where I finished in the top 14% (rank #423 out of 3,062 participants). It decides whether a person can safely afford a purchase right now, and tells them what to do instead when they cannot.

<p>
  <a href="https://mi-bilal.github.io/buy-or-wait/"><img src="https://img.shields.io/badge/Live_site-00EA64?style=for-the-badge&logoColor=black" alt="Live site"></a>
  <img src="https://img.shields.io/badge/HackerRank-Top_14%25-0E141B?style=for-the-badge&logo=hackerrank&logoColor=00EA64" alt="HackerRank Orchestrate, top 14 percent">
  <img src="https://img.shields.io/badge/Python-3.11+-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python 3.11+">
  <img src="https://img.shields.io/badge/tests-215_passing-2EA44F?style=for-the-badge" alt="215 tests passing">
  <img src="https://img.shields.io/badge/mypy-strict-1F5082?style=for-the-badge" alt="mypy strict">
</p>

## The idea

- **A forecast instead of a snapshot.** The balance is projected day by day for the next 90 days, because bills, salary and other commitments keep moving it after the purchase.
- **The weakest day decides.** A payment is safe only if the balance stays at or above the minimum the person wants to keep on every one of those days.
- **Landing exactly on the minimum is allowed.** A day that ends on the minimum passes, while a day that ends one cent below it does not.

<img src="assets/weakest-day.png" alt="A 90 day balance forecast with the minimum line, the weakest day marked, and the balance that would result from paying in full today." width="100%">

The green line is the forecast, the red line is the balance that paying in full today would produce, and the marked point is the weakest day, which sets how much can safely be paid.

## What it returns

- **Safe amount today:** the most that can be paid now without breaking the minimum.
- **How to pay:** in full, partially, in installments, later, or not at all.
- **Earliest safe date:** the first day from which a full payment is safe.
- **Spending changes:** anything that would have to change for the plan to work.
- **Reason:** a short written explanation of the decision.

## How it works

```mermaid
flowchart LR
    A[Dataset] --> B[Load and validate]
    B --> C[Read evidence<br/>messages and receipts]
    C --> D[Check the evidence]
    D --> E[90 day forecast<br/>and plan selection]
    E --> F[Independent validation]
    F --> G[Write output.csv]
    G --> H[Reports]
```

The workflow runs as seven checkpointed steps, so an interrupted run can be resumed from where it stopped.

- **Forecast.** Repeating bills and salary are inferred from the transaction history, and the rule that estimates each recurring amount is interchangeable, so several estimators could be compared against one another. All money is held as `Decimal` values rounded to cents, since binary floating point cannot represent amounts such as 0.1 + 0.2 exactly.
- **Evidence.** Messages and receipts can carry what the history lacks, such as a confirmed bill or a postponed payment. A Groq language model extracts those facts and nothing more, and without an API key a keyword reader takes its place so the system still runs end to end.
- **Safeguards.** Every amount, date and percentage the model returns must appear literally in the source text or it is discarded, and instructions embedded in a message are treated as content rather than as commands.
- **Decision.** The forecast and the choice of plan are deterministic Python, ranked by the challenge's rules: no spending changes first, then the lower total, the earlier first payment and the fewer payments.
- **Verification.** A separate validator re-simulates the chosen plan before any row is written, and a saved run can be replayed to produce an identical file byte for byte.
- **Quality.** 215 tests, including metamorphic tests that alter an input in ways that should not change the answer, with ruff and strict mypy both passing.

## Results

Against the 25 solved samples, the number answered correctly for each field was:

| Field | Correct |
| --- | --- |
| spending changes needed | 21 / 25 |
| payment method | 20 / 25 |
| affordability status | 19 / 25 |
| payment plan | 19 / 25 |
| earliest full-payment date | 18 / 25 |

All 250 answers in `output.csv` passed the independent validator.

## Repository layout

| Path | Contents |
| --- | --- |
| `code/buy_or_wait/loaders.py`, `models.py` | strict loading of every CSV and image path, with `Decimal` money |
| `code/buy_or_wait/recurrence.py` | detection of repeating bills and salary from history |
| `code/buy_or_wait/engine.py` | the 90 day forecast, safe amount, earliest date and plan selection |
| `code/buy_or_wait/evidence.py`, `groq_client.py`, `prompts.py` | extraction of facts from messages and receipts, with the safeguards above |
| `code/buy_or_wait/image_arithmetic.py` | consistency checks on numbers read from receipts |
| `code/buy_or_wait/validation.py` | the independent validator |
| `code/buy_or_wait/pipeline.py` | the seven step workflow with checkpoints |
| `code/evaluation/` | scoring against the 25 solved samples |
| `code/tests/` | the 215 tests |
| `docs/` | the live site |
| `output.csv` | the submitted answers, one row for each of the 250 requests |

## Running it

Python 3.11 or newer is required, and every command below is run from the repository root.

### Linux and macOS

```bash
git clone https://github.com/mi-bilal/buy-or-wait.git
cd buy-or-wait
python3 -m venv .venv
.venv/bin/python -m pip install -r code/requirements-dev.txt

.venv/bin/python code/main.py preflight --dataset-dir dataset
.venv/bin/python code/main.py run --dataset-dir dataset --output output.csv
.venv/bin/python code/evaluation/main.py samples --dataset-dir dataset
```

### Windows (PowerShell)

```powershell
git clone https://github.com/mi-bilal/buy-or-wait.git
cd buy-or-wait
py -3 -m venv .venv
.venv\Scripts\python.exe -m pip install -r code\requirements-dev.txt

.venv\Scripts\python.exe code\main.py preflight --dataset-dir dataset
.venv\Scripts\python.exe code\main.py run --dataset-dir dataset --output output.csv
.venv\Scripts\python.exe code\evaluation\main.py samples --dataset-dir dataset
```

### Reading messages and receipts with a model (optional)

Copy `code/.env.example` to `.env` in the repository root and add your own Groq key after the `=` sign. The file is excluded by `.gitignore`, so it is never committed. Without a key, the run is offline and uses the keyword reader.

```bash
cp code/.env.example .env                  # Linux and macOS
```
```powershell
Copy-Item code\.env.example .env           # Windows
```

### Tests and checks

```bash
cd code
../.venv/bin/python -m pytest
../.venv/bin/python -m ruff check .
../.venv/bin/python -m mypy buy_or_wait
```
```powershell
cd code
..\.venv\Scripts\python.exe -m pytest
..\.venv\Scripts\python.exe -m ruff check .
..\.venv\Scripts\python.exe -m mypy buy_or_wait
```

The remaining commands are `replay`, `inspect --request-id <id>`, `validate` and `package`, and `--help` lists the options of each.

## Credits

The challenge, the dataset and the problem statement come from HackerRank and are included here as they were provided. The solution is my own work.

Built by Muhammad Bilal.
