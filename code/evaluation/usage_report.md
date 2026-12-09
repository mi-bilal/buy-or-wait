# Final-run model usage

Run: `ac8ecb95d10a420f92b7248a947bf865`

Output SHA-256: `7ddac6f69cfe03d435210076515dbe3e4d2c9b31d286ab9c0ce1c44466163035`

Evidence manifest SHA-256: `8aeeef6f29faa25547412ec5f7171a502eb1eca5836a0c191b36d481483bdf7f`

Requests: 250. Mode: offline. Degraded: true.

This report separates new calls during this invocation from the full evidence lineage used to produce the output. Reused extraction calls retain their original timestamps and counters; deterministic replay makes no new calls.

Current invocation: 0 new calls, 0 input tokens, 0 output tokens, 0 total tokens (0.00 per request); estimated new-call cost USD 0.00000000 (0.00000000 per request).

Reused extraction lineage: 0 calls. The table below describes the complete inference lineage, including acquisition performed before this invocation.

| Provider / model | Lineage calls | Retries | Input | Output | Cached input | Total tokens | Tokens/request | Cost USD | Cost/request USD | Latency ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Overall** | 0 | 0 | 0 | 0 | 0 | 0 | 0.00 | 0.00000000 | 0.00000000 | 0 |

Pipeline duration: 37202 ms. Rate-limit waits in evidence lineage: 0 ms.

Calls without provider token counters: 0. Failed calls with unavailable counters are reported as unknown, not asserted to have zero billed usage.

Billing assumption: configured free tier. Costs above are theoretical list-price estimates, not an invoice or a claim of actual billed spend.

Pricing retrieved 2026-09-13: [Groq model table](https://console.groq.com/docs/models). GPT-OSS cached input uses the documented 50% discount.

| Provider / model | New calls this invocation | New input | New output | New cost USD |
| --- | ---: | ---: | ---: | ---: |

Pricing reference:

| Model | Input USD / 1M | Output USD / 1M |
| --- | ---: | ---: |
| openai/gpt-oss-120b | 0.15 | 0.60 |
| openai/gpt-oss-20b | 0.075 | 0.30 |
| qwen/qwen3.6-27b | 0.60 | 3.00 |
| qwen/qwen3.8-27b | 0.80 | 4.00 |

No hosted model was called for this degraded offline evidence run. This is not a strict multimodal submission result.
