"""Credential-safe capability diagnostics with persisted accounting."""

from __future__ import annotations

import json
from pathlib import Path

from dotenv import load_dotenv

from .groq_client import GroqError, GroqGateway
from .telemetry import LocalTelemetry


def main() -> int:
    load_dotenv(Path.cwd() / ".env", override=False)
    cache = Path.cwd() / ".buy_or_wait"
    cache.mkdir(exist_ok=True)
    gateway = GroqGateway(telemetry=LocalTelemetry(cache / "probe.jsonl"))
    capabilities: dict[str, object] = {}
    try:
        capabilities = gateway.probe(vision=True)
        print(json.dumps(capabilities, indent=2))
        return 0
    except GroqError as exc:
        print(str(exc))
        return 4
    finally:
        (cache / "probe.json").write_text(json.dumps({
            "capabilities": capabilities,
            "usage": [record.model_dump(mode="json") for record in gateway.usage],
        }, indent=2), encoding="utf-8")
        gateway.close()


if __name__ == "__main__":
    raise SystemExit(main())
