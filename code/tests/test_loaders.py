"""Trust-boundary tests use generated participant files, never copied corpus answers."""

from __future__ import annotations

import csv
from datetime import date
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest
from PIL import Image
from pydantic import ValidationError
from test_engine import START, event, profile, request

from buy_or_wait.errors import DatasetError
from buy_or_wait.loaders import image_path, load_dataset, parse_boolean, parse_date, parse_decimal
from buy_or_wait.models import (
    OUTPUT_COLUMNS,
    Currency,
    ExchangeRate,
    FinancialEvent,
    FinancialProfile,
    ImageLink,
    Message,
    Money,
    PaymentOption,
    Request,
)


def write_rows(path: Path, columns: tuple[str, ...], rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            normalized = {}
            for key, value in row.items():
                if isinstance(value, (list, tuple)):
                    normalized[key] = "|".join(value)
                elif isinstance(value, bool):
                    normalized[key] = str(value).lower()
                else:
                    normalized[key] = "" if value is None else str(value)
            writer.writerow(normalized)


def tiny_dataset(path: Path, *, missing_amount: bool = False) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    current = request()
    files = (
        ("financial_profiles.csv", FinancialProfile, [profile().model_dump(mode="json")]),
        ("financial_events.csv", FinancialEvent, [event(1, START, None if missing_amount else "50", status="pending").model_dump(mode="json")]),
        ("requests.csv", Request, [current.model_dump(mode="json")]),
        ("request_payment_options.csv", PaymentOption, []),
        ("exchange_rates.csv", ExchangeRate, []), ("messages.csv", Message, []),
        ("images.csv", ImageLink, []),
    )
    for filename, model, rows in files:
        write_rows(path / filename, tuple(model.model_fields), rows)
    write_rows(path / "sample_requests.csv", tuple(Request.model_fields) + OUTPUT_COLUMNS[1:], [])
    write_rows(path / "output.csv", OUTPUT_COLUMNS, [{"request_id": current.request_id}])
    return path


@pytest.mark.parametrize("value", ["NaN", "Infinity", "-1", "1,000", " 1", "1 ", "1e3", "1.0.0", ""])
def test_invalid_money_rejected(value: str) -> None:
    with pytest.raises(ValueError):
        parse_decimal(value)


def test_decimal_precision_and_strict_domain_boundary() -> None:
    assert parse_decimal("9007199254740993.01") == Decimal("9007199254740993.01")
    with pytest.raises(ValidationError):
        Money.model_validate({"amount": 1.5, "currency": Currency.USD})
    money = Money(amount=Decimal("1.50"), currency=Currency.USD)
    with pytest.raises(ValidationError):
        money.amount = Decimal("2")


@pytest.mark.parametrize("value", ["2026-2-01", "2026-02-30", "01/02/2026", ""])
def test_invalid_date_rejected(value: str) -> None:
    with pytest.raises(ValueError):
        parse_date(value)


def test_boolean_is_not_generic_truthiness() -> None:
    assert parse_boolean("false") is False
    with pytest.raises(ValueError):
        parse_boolean("False")


def test_reads_complete_generated_dataset(tmp_path: Path) -> None:
    data = load_dataset(tiny_dataset(tmp_path / "dataset"))
    assert len(data.hashes) == 9
    assert len(data.requests) == 1
    assert not hasattr(data, "sample_outputs")


def test_missing_image_coverage_rejected(tmp_path: Path) -> None:
    with pytest.raises(DatasetError, match="Blank event"):
        load_dataset(tiny_dataset(tmp_path / "dataset", missing_amount=True))


def test_linked_png_is_actually_read_and_hashed(tmp_path: Path) -> None:
    path = tiny_dataset(tmp_path / "dataset", missing_amount=True)
    write_rows(path / "images.csv", tuple(ImageLink.model_fields), [{
        "image_id": "image_9000", "user_id": "user_9000", "request_id": "request_9000", "related_event_id": "event_9001",
    }])
    media = path / "media" / "images"
    media.mkdir(parents=True)
    Image.new("RGBA", (10, 10), "white").save(media / "image_9000.png")
    data = load_dataset(path)
    assert "media/images/image_9000.png" in data.hashes
    (media / "image_9000.png").write_bytes(b"not a PNG")
    with pytest.raises(DatasetError):
        load_dataset(path)


@pytest.mark.parametrize("identifier", ["../image_9", "image_9/../../secret", "image_9.png", "C:\\private", "image_9\x00"])
def test_media_path_traversal_rejected(tmp_path: Path, identifier: str) -> None:
    with pytest.raises(DatasetError):
        image_path(tmp_path, identifier)


def test_duplicate_and_orphan_rejected(tmp_path: Path) -> None:
    path = tiny_dataset(tmp_path / "dataset")
    raw = profile().model_dump(mode="json")
    write_rows(path / "financial_profiles.csv", tuple(FinancialProfile.model_fields), [raw, raw])
    with pytest.raises(DatasetError, match="Duplicate"):
        load_dataset(path)
    write_rows(path / "financial_profiles.csv", tuple(FinancialProfile.model_fields), [])
    with pytest.raises(DatasetError, match="unknown user"):
        load_dataset(path)


def test_missing_directional_fx_rejected(tmp_path: Path) -> None:
    path = tiny_dataset(tmp_path / "dataset")
    raw = event(1, date(2030, 5, 1), "100", status="pending").model_dump(mode="json")
    raw["currency"] = "EUR"
    write_rows(path / "financial_events.csv", tuple(FinancialEvent.model_fields), [raw])
    with pytest.raises(DatasetError, match="directional FX"):
        load_dataset(path)


def test_template_cannot_contain_answers(tmp_path: Path) -> None:
    path = tiny_dataset(tmp_path / "dataset")
    write_rows(path / "output.csv", OUTPUT_COLUMNS, [{"request_id": "request_9000", "amount_safe_to_pay": "400"}])
    with pytest.raises(DatasetError, match="remain blank"):
        load_dataset(path)
