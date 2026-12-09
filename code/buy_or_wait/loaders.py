"""CSV trust boundary: exact strings, explicit parsing, and whole-corpus integrity."""

from __future__ import annotations

import csv
import hashlib
import re
from datetime import date, datetime
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import TypeVar

from PIL import Image, UnidentifiedImageError
from pydantic import ValidationError

from .errors import DatasetError
from .models import (
    OUTPUT_COLUMNS,
    Currency,
    DatasetBundle,
    Direction,
    EventStatus,
    EventType,
    ExchangeRate,
    FinancialEvent,
    FinancialProfile,
    Flexibility,
    FrozenModel,
    ImageLink,
    Message,
    OutputRow,
    PaymentOption,
    Request,
    RequestType,
)

T = TypeVar("T", bound=FrozenModel)


class RawCSVRecord(FrozenModel):
    """All input values remain strings until a named parser handles each field."""

    cells: dict[str, str]


def sha256_file(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def parse_decimal(text: str) -> Decimal:
    if not re.fullmatch(r"[0-9]+(?:\.[0-9]+)?", text):
        raise ValueError("Expected a nonnegative plain decimal string")
    try:
        amount = Decimal(text)
    except InvalidOperation as exc:
        raise ValueError("Invalid decimal") from exc
    if not amount.is_finite():
        raise ValueError("Non-finite money")
    return amount


def parse_date(text: str) -> date:
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", text):
        raise ValueError("Expected YYYY-MM-DD")
    return date.fromisoformat(text)


def parse_integer(text: str) -> int:
    if not re.fullmatch(r"[0-9]+", text):
        raise ValueError("Expected unsigned integer")
    return int(text)


def parse_boolean(text: str) -> bool:
    if text not in {"true", "false"}:
        raise ValueError("Expected true or false")
    return text == "true"


def _pipe(text: str) -> tuple[str, ...]:
    parts = tuple(text.split("|")) if text else ()
    if any(not part or part != part.strip() for part in parts) or len(parts) != len(set(parts)):
        raise ValueError("Invalid or duplicate pipe-separated value")
    return parts


def read_csv(path: Path, columns: tuple[str, ...]) -> tuple[RawCSVRecord, ...]:
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle, strict=True)
            if tuple(reader.fieldnames or ()) != columns:
                raise DatasetError(f"{path.name}: incorrect header or column order")
            records: list[RawCSVRecord] = []
            for line, cells in enumerate(reader, 2):
                if None in cells or any(value is None for value in cells.values()):
                    raise DatasetError(f"{path.name}:{line}: incorrect field count")
                # DictReader's annotation permits None; the branch above rejects it.
                record = RawCSVRecord.model_validate({"cells": cells})
                if any("\x00" in value for value in record.cells.values()):
                    raise DatasetError(f"{path.name}:{line}: NUL byte")
                records.append(record)
            return tuple(records)
    except (OSError, UnicodeError, csv.Error, ValidationError) as exc:
        raise DatasetError(f"Cannot read valid UTF-8 CSV: {path.name}") from exc


def _columns(model: type[FrozenModel]) -> tuple[str, ...]:
    return tuple(model.model_fields)


def _normalize(row: RawCSVRecord, model: type[T]) -> T:
    values: dict[str, object] = dict(row.cells)
    decimal_fields = {
        "current_available_balance", "minimum_balance_to_keep", "amount", "minimum_allowed_amount",
        "requested_amount", "payment_amount", "financing_fee", "total_payable_amount", "rate",
        "amount_safe_to_pay",
    }
    date_fields = {
        "event_date", "settlement_date", "request_date", "desired_completion_date",
        "first_payment_date", "rate_date", "earliest_date_for_full_payment",
    }
    integers = {"max_installment_months", "number_of_payments", "payment_frequency_days"}
    lists = {
        "financial_priorities", "expense_categories_to_protect",
        "expense_categories_user_is_willing_to_reduce", "expense_categories_user_is_willing_to_stop",
        "payment_methods_user_will_consider",
    }
    nullable = {
        "amount", "minimum_allowed_amount", "settlement_date", "linked_event_id",
        "max_installment_months", "payment_frequency_days", "earliest_date_for_full_payment",
    }
    for key, text in row.cells.items():
        if text == "" and (key in nullable or (
            model in {Message, ImageLink} and key in {"request_id", "related_event_id"}
        )):
            values[key] = None
        elif key in decimal_fields:
            values[key] = parse_decimal(text)
        elif key in date_fields:
            values[key] = parse_date(text)
        elif key in integers:
            values[key] = parse_integer(text)
        elif key in lists:
            values[key] = _pipe(text)
        elif key == "allows_partial_payment":
            values[key] = parse_boolean(text)
        elif key in {"home_currency", "currency", "from_currency", "to_currency"}:
            values[key] = Currency(text)
        elif key == "event_type":
            values[key] = EventType(text)
        elif key == "direction":
            values[key] = Direction(text)
        elif key == "status":
            values[key] = EventStatus(text)
        elif key == "flexibility":
            values[key] = Flexibility(text)
        elif key == "request_type":
            values[key] = RequestType(text)
        elif key == "sent_at":
            timestamp = datetime.fromisoformat(text.replace("Z", "+00:00"))
            if timestamp.tzinfo is None:
                raise ValueError("Message timestamp needs a timezone")
            values[key] = timestamp
    return model.model_validate(values)


def _load(path: Path, model: type[T]) -> tuple[T, ...]:
    records = read_csv(path, _columns(model))
    result: list[T] = []
    for line, raw in enumerate(records, 2):
        try:
            result.append(_normalize(raw, model))
        except (ValueError, TypeError) as exc:
            # Never echo a raw input row (which may contain private identifiers).
            raise DatasetError(f"{path.name}:{line}: invalid {model.__name__}") from exc
    return tuple(result)


def _unique(items: tuple[T, ...], key: str, label: str) -> dict[str, T]:
    mapped: dict[str, T] = {}
    for item in items:
        value = str(getattr(item, key))
        if value in mapped:
            raise DatasetError(f"Duplicate {label} ID")
        mapped[value] = item
    return mapped


def _sample_rows(path: Path) -> tuple[RawCSVRecord, ...]:
    columns = _columns(Request) + OUTPUT_COLUMNS[1:]
    return read_csv(path / "sample_requests.csv", columns)


def load_sample_outputs(dataset_dir: Path) -> dict[str, OutputRow]:
    """Gold labels are available through this evaluation-only entry point."""
    outputs = tuple(_normalize(RawCSVRecord(cells={
        key: raw.cells[key] for key in OUTPUT_COLUMNS
    }), OutputRow) for raw in _sample_rows(dataset_dir))
    return _unique(outputs, "request_id", "sample output")


def image_path(dataset_dir: Path, image_id: str) -> Path:
    if not re.fullmatch(r"image_[0-9]+", image_id):
        raise DatasetError("Unsafe image identifier")
    base = (dataset_dir / "media" / "images").resolve()
    if not base.is_relative_to(dataset_dir.resolve()):
        raise DatasetError("Media directory escapes the dataset")
    candidate = (base / f"{image_id}.png").resolve()
    if not candidate.is_relative_to(base) or candidate.is_symlink():
        raise DatasetError("Media path escapes the dataset")
    return candidate


def _validate_image(path: Path) -> None:
    try:
        with path.open("rb") as handle:
            if handle.read(8) != b"\x89PNG\r\n\x1a\n":
                raise DatasetError("Linked image is not PNG")
        with Image.open(path) as image:
            if image.format != "PNG" or min(image.size) < 1 or image.width * image.height > 40_000_000:
                raise DatasetError("Unsupported linked image dimensions")
            image.verify()
    except (OSError, UnidentifiedImageError, Image.DecompressionBombError) as exc:
        raise DatasetError(f"Missing or malformed local image: {path.name}") from exc


def load_dataset(dataset_dir: Path) -> DatasetBundle:
    path = dataset_dir.resolve()
    if not path.is_dir():
        raise DatasetError("Dataset directory does not exist")
    profiles = _load(path / "financial_profiles.csv", FinancialProfile)
    events = _load(path / "financial_events.csv", FinancialEvent)
    requests = _load(path / "requests.csv", Request)
    sample_requests = tuple(_normalize(RawCSVRecord(cells={
        key: raw.cells[key] for key in Request.model_fields
    }), Request) for raw in _sample_rows(path))
    options = _load(path / "request_payment_options.csv", PaymentOption)
    rates = _load(path / "exchange_rates.csv", ExchangeRate)
    messages = _load(path / "messages.csv", Message)
    images = _load(path / "images.csv", ImageLink)
    template = read_csv(path / "output.csv", OUTPUT_COLUMNS)
    profile_map = _unique(profiles, "user_id", "profile")
    event_map = _unique(events, "event_id", "event")
    request_map = _unique(requests + sample_requests, "request_id", "request")
    _unique(options, "payment_option_id", "payment option")
    _unique(messages, "message_id", "message")
    _unique(images, "image_id", "image")
    for request in request_map.values():
        if request.user_id not in profile_map:
            raise DatasetError("Request has an unknown user")
    for event in events:
        if event.user_id not in profile_map:
            raise DatasetError("Event has an unknown user")
        if event.linked_event_id:
            linked = event_map.get(event.linked_event_id)
            if linked is None or linked.user_id != event.user_id or linked.event_id == event.event_id:
                raise DatasetError("Invalid event lifecycle link")
    sources: tuple[Message | ImageLink, ...] = (*messages, *images)
    for source in sources:
        if source.user_id not in profile_map:
            raise DatasetError("Evidence has an unknown user")
        if source.request_id:
            source_request = request_map.get(source.request_id)
            if source_request is None or source_request.user_id != source.user_id:
                raise DatasetError("Evidence/request ownership mismatch")
        if source.related_event_id:
            linked = event_map.get(source.related_event_id)
            if linked is None or linked.user_id != source.user_id:
                raise DatasetError("Evidence/event ownership mismatch")
    covered = {image.related_event_id for image in images}
    if any(event.amount is None and event.event_id not in covered for event in events):
        raise DatasetError("Blank event amount without linked local image")
    for option in options:
        option_request = request_map.get(option.request_id)
        if option_request is None:
            raise DatasetError("Payment option has unknown request")
        if option.total_payable_amount != option_request.requested_amount + option.financing_fee:
            raise DatasetError("Payment option fee arithmetic mismatch")
        if option.first_payment_date < option_request.request_date:
            raise DatasetError("Payment option starts before request")
    rate_keys = {(rate.rate_date, rate.from_currency, rate.to_currency) for rate in rates}
    if len(rate_keys) != len(rates):
        raise DatasetError("Duplicate dated FX key")
    for event in events:
        home = profile_map[event.user_id].home_currency
        if event.currency != home and event.settlement_date is not None:
            if (event.settlement_date, event.currency, home) not in rate_keys:
                raise DatasetError("Missing exact dated directional FX rate")
    order = tuple(raw.cells["request_id"] for raw in template)
    if order != tuple(request.request_id for request in requests):
        raise DatasetError("Output template/request order mismatch")
    if any(raw.cells[key] for raw in template for key in OUTPUT_COLUMNS[1:]):
        raise DatasetError("Dataset output template must remain blank")
    filenames = (
        "financial_profiles.csv", "financial_events.csv", "requests.csv", "sample_requests.csv",
        "request_payment_options.csv", "exchange_rates.csv", "messages.csv", "images.csv", "output.csv",
    )
    hashes = {name: sha256_file(path / name) for name in filenames}
    for link in images:
        media = image_path(path, link.image_id)
        _validate_image(media)
        hashes[f"media/images/{link.image_id}.png"] = sha256_file(media)
    return DatasetBundle(
        path=path, profiles=profile_map, events=events, requests=requests,
        sample_requests=sample_requests, payment_options=options, messages=messages,
        images=images, exchange_rates=rates, hashes=hashes, template_order=order,
    )


def load_output(path: Path) -> tuple[OutputRow, ...]:
    return _load(path, OutputRow)
