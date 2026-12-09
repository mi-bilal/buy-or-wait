"""Transformation-based integration checks, using synthetic data and a fake VLM.

The VLM test proves representation/routing/resolution invariance, not OCR model
accuracy. It never contacts a provider or accesses the participant corpus.
"""

from __future__ import annotations

import base64
import hashlib
import io
from collections.abc import Callable, Sequence
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any, cast

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from PIL import Image, ImageDraw, PngImagePlugin
from test_engine import START, bundle, event, profile, request

from buy_or_wait.engine import analyze_request
from buy_or_wait.evidence import extract_evidence
from buy_or_wait.evidence_types import AtomicFact, EvidenceResult, UsageRecord
from buy_or_wait.groq_client import GroqGateway
from buy_or_wait.models import DatasetBundle, FinancialEvent, ImageLink, Message, PaymentOption
from buy_or_wait.validation import parse_payment_plan, parse_spending_actions, validate_decision

D = Decimal


def supported_history() -> tuple[FinancialEvent, ...]:
    rows = []
    for month in range(1, 5):
        rows.extend((
            event(month, date(2030, month, 5), "100", category="rent", description="Monthly rent"),
            event(10 + month, date(2030, month, 7), "30", category="streaming", description="Streaming plan",
                  flexibility="reducible_or_stoppable", minimum="10"),
            event(20 + month, date(2030, month, 15), "400", category="salary", description="Monthly payroll", direction="credit"),
        ))
    rows.extend(event(30 + index, START - timedelta(days=7 * (8 - index)), "21", category="groceries",
                      description=f"Rotating grocery merchant {index}") for index in range(8))
    return tuple(rows)


def installment_options() -> tuple[PaymentOption, ...]:
    return tuple(PaymentOption(
        payment_option_id=f"payment_option_{80000 + index}", request_id=request().request_id,
        payment_method="installments", payment_amount=amount, number_of_payments=count,
        first_payment_date=START + timedelta(days=1), payment_frequency_days=30,
        financing_fee=fee, total_payable_amount=amount * count,
    ) for index, amount, count, fee in ((1, D("200"), 2, D("0")), (2, D("135"), 3, D("5"))))


def rich_bundle() -> DatasetBundle:
    return bundle(profile("1000", preferences=("installments",)), request("400", deadline_days=90),
                  supported_history(), installment_options())


def rename_ids(data: DatasetBundle, evidence: EvidenceResult, transform: Callable[[int], int]) -> tuple[DatasetBundle, EvidenceResult]:
    def renamed(identifier: str | None) -> str | None:
        if identifier is None:
            return None
        prefix, suffix = identifier.rsplit("_", 1)
        return f"{prefix}_{transform(int(suffix))}"

    profiles = {cast(str, renamed(key)): value.model_copy(update={"user_id": renamed(value.user_id)}) for key, value in data.profiles.items()}
    requests = tuple(row.model_copy(update={"request_id": renamed(row.request_id), "user_id": renamed(row.user_id)}) for row in data.requests)
    events = tuple(row.model_copy(update={"event_id": renamed(row.event_id), "user_id": renamed(row.user_id),
                                          "linked_event_id": renamed(row.linked_event_id)}) for row in data.events)
    options = tuple(row.model_copy(update={"payment_option_id": renamed(row.payment_option_id), "request_id": renamed(row.request_id)}) for row in data.payment_options)
    messages = tuple(row.model_copy(update={"message_id": renamed(row.message_id), "user_id": renamed(row.user_id),
                                            "request_id": renamed(row.request_id), "related_event_id": renamed(row.related_event_id)}) for row in data.messages)
    images = tuple(row.model_copy(update={"image_id": renamed(row.image_id), "user_id": renamed(row.user_id),
                                          "request_id": renamed(row.request_id), "related_event_id": renamed(row.related_event_id)}) for row in data.images)
    facts = tuple(row.model_copy(update={"user_id": renamed(row.user_id), "source_id": renamed(row.source_id),
                                         "target_event_id": renamed(row.target_event_id)}) for row in evidence.facts)
    return data.model_copy(update={"profiles": profiles, "requests": requests, "events": events,
                                    "payment_options": options, "messages": messages, "images": images,
                                    "template_order": tuple(cast(str, renamed(key)) for key in data.template_order)}), evidence.model_copy(update={
        "facts": facts, "resolved_amounts": {cast(str, renamed(key)): value for key, value in evidence.resolved_amounts.items()},
        "unresolved_event_ids": tuple(cast(str, renamed(key)) for key in evidence.unresolved_event_ids),
        "unknown_liability_users": tuple(cast(str, renamed(key)) for key in evidence.unknown_liability_users),
    })


def test_event_and_option_row_reversal_preserves_output_and_daily_ledger() -> None:
    data = rich_bundle()
    first = analyze_request(data, data.requests[0], EvidenceResult())
    reordered = data.model_copy(update={"events": tuple(reversed(data.events)), "payment_options": tuple(reversed(data.payment_options))})
    second = analyze_request(reordered, reordered.requests[0], EvidenceResult())
    assert first.output.csv_dict() == second.output.csv_dict()
    assert first.forecast.ledger == second.forecast.ledger
    assert first.chosen_plan == second.chosen_plan
    assert validate_decision(reordered, reordered.requests[0], EvidenceResult(), second.output).valid


@pytest.mark.parametrize("reverse", [False, True])
def test_bijective_id_renaming_preserves_non_tied_economic_choice(reverse: bool) -> None:
    data = rich_bundle()
    paid = event(200, START - timedelta(days=2), None, category="shopping", description="Single purchase")
    duplicate = event(201, START + timedelta(days=2), "50", status="pending", category="shopping", description="Pending duplicate", linked=paid.event_id)
    source_id = f"message_{88000}"
    cancel = AtomicFact(user_id=data.requests[0].user_id, source_id=source_id, action="cancel",
                        target_event_id=duplicate.event_id, cash_state="cancelled")
    image = ImageLink(image_id=f"image_{79000}", user_id=paid.user_id, request_id=data.requests[0].request_id, related_event_id=paid.event_id)
    data = data.model_copy(update={"events": (*data.events, paid, duplicate), "images": (image,), "messages": (Message(
        message_id=source_id, user_id=data.requests[0].user_id, request_id=data.requests[0].request_id,
        related_event_id=duplicate.event_id, sent_at=datetime(2030, 4, 30, tzinfo=UTC), source_type="bank",
        message_text="The duplicate authorization is cancelled.",
    ),)})
    evidence = EvidenceResult(facts=(cancel,), resolved_amounts={paid.event_id: D("50")})
    transform = (lambda value: 10000000 - value) if reverse else (lambda value: value * 3 + 500000)
    renamed, renamed_evidence = rename_ids(data, evidence, transform)
    first = analyze_request(data, data.requests[0], evidence)
    second = analyze_request(renamed, renamed.requests[0], renamed_evidence)
    before, after = first.output.csv_dict(), second.output.csv_dict()
    before.pop("request_id")
    after.pop("request_id")
    assert before == after
    assert first.forecast.ledger == second.forecast.ledger
    assert first.chosen_plan is not None and second.chosen_plan is not None
    original = first.chosen_plan.payment_option_id
    assert original is not None
    assert second.chosen_plan.payment_option_id == f"payment_option_{transform(int(original.rsplit('_', 1)[1]))}"
    assert validate_decision(renamed, renamed.requests[0], renamed_evidence, second.output).valid


def test_numeric_tie_break_survives_order_preserving_id_rename() -> None:
    data = rich_bundle()
    option = data.payment_options[0]
    data = data.model_copy(update={"payment_options": (option.model_copy(update={"payment_option_id": f"payment_option_{100000}"}), option)})
    first = analyze_request(data, data.requests[0], EvidenceResult())
    renamed, evidence = rename_ids(data, EvidenceResult(), lambda number: number * 7 + 1)
    second = analyze_request(renamed, renamed.requests[0], evidence)
    assert first.chosen_plan is not None and second.chosen_plan is not None
    assert first.chosen_plan.payment_option_id == option.payment_option_id
    assert second.chosen_plan.payment_option_id == f"payment_option_{int(option.payment_option_id.rsplit('_', 1)[1]) * 7 + 1}"
    assert first.output.payment_plan == second.output.payment_plan


def test_other_user_and_future_messages_do_not_change_evidence_or_decision(tmp_path: Path) -> None:
    data = rich_bundle()
    original = extract_evidence(data, data.requests, mode="offline", cache_dir=tmp_path / "before")
    text = "Your monthly salary increases to USD 999999 effective 2030-05-15."
    irrelevant = Message(message_id=f"message_{870001}", user_id=f"user_{870001}", request_id=None,
                         related_event_id=None, sent_at=datetime(2030, 4, 30, tzinfo=UTC), source_type="employer", message_text=text)
    future = irrelevant.model_copy(update={"message_id": f"message_{870002}", "user_id": data.requests[0].user_id,
                                            "sent_at": datetime(2030, 5, 2, tzinfo=UTC)})
    unrelated_profile = next(iter(data.profiles.values())).model_copy(update={"user_id": irrelevant.user_id})
    amended = data.model_copy(update={"messages": (future, irrelevant), "profiles": {**data.profiles, irrelevant.user_id: unrelated_profile}})
    extracted = extract_evidence(amended, amended.requests, mode="offline", cache_dir=tmp_path / "after")
    assert extracted.facts == original.facts == ()
    assert analyze_request(data, data.requests[0], original).output == analyze_request(amended, amended.requests[0], extracted).output


@settings(max_examples=12, deadline=None)
@given(multiplier=st.integers(min_value=1, max_value=25))
def test_whole_forecast_scales_exactly_with_monetary_unit(multiplier: int) -> None:
    data = rich_bundle()
    factor = D(multiplier)
    scaled_profiles = {key: value.model_copy(update={"current_available_balance": value.current_available_balance * factor,
                                                      "minimum_balance_to_keep": value.minimum_balance_to_keep * factor}) for key, value in data.profiles.items()}
    scaled_requests = tuple(value.model_copy(update={"requested_amount": value.requested_amount * factor}) for value in data.requests)
    scaled_events = tuple(value.model_copy(update={"amount": value.amount * factor if value.amount is not None else None,
                                                    "minimum_allowed_amount": value.minimum_allowed_amount * factor if value.minimum_allowed_amount is not None else None}) for value in data.events)
    scaled_options = tuple(value.model_copy(update={"payment_amount": value.payment_amount * factor,
                                                     "financing_fee": value.financing_fee * factor,
                                                     "total_payable_amount": value.total_payable_amount * factor}) for value in data.payment_options)
    scaled = data.model_copy(update={"profiles": scaled_profiles, "requests": scaled_requests, "events": scaled_events, "payment_options": scaled_options})
    first = analyze_request(data, data.requests[0], EvidenceResult())
    second = analyze_request(scaled, scaled.requests[0], EvidenceResult())
    assert second.output.amount_safe_to_pay == first.output.amount_safe_to_pay * factor
    assert second.output.affordability_status == first.output.affordability_status
    assert second.output.recommended_payment_method == first.output.recommended_payment_method
    assert second.output.earliest_date_for_full_payment == first.output.earliest_date_for_full_payment
    assert [(point.date, point.balance) for point in second.forecast.ledger] == [(point.date, point.balance * factor) for point in first.forecast.ledger]
    assert [(payment.date, payment.amount) for payment in parse_payment_plan(second.output.payment_plan)] == [(payment.date, payment.amount * factor) for payment in parse_payment_plan(first.output.payment_plan)]
    assert [(action.action, action.event_id, action.new_amount) for action in parse_spending_actions(second.output.spending_changes_needed)] == [(action.action, action.event_id, action.new_amount * factor if action.new_amount is not None else None) for action in parse_spending_actions(first.output.spending_changes_needed)]
    assert validate_decision(scaled, scaled.requests[0], EvidenceResult(), second.output).valid


class SyntheticVisionGateway:
    """Fake extraction response, conditional on the expected synthetic pixels."""

    def __init__(self, pixel_hash: str) -> None:
        self.pixel_hash = pixel_hash
        self.capabilities: dict[str, Any] = {"text_models": ["synthetic-text"], "vision_models": ["synthetic-vision"]}
        self.usage: list[UsageRecord] = []

    def route_models(self, models: Sequence[str], stage: str, cached_models: set[str]) -> list[str]:
        return list(models)

    def complete(self, **kwargs: Any) -> dict[str, Any]:
        for part in kwargs["content"]:
            if part.get("type") != "image_url":
                continue
            image_bytes = base64.b64decode(part["image_url"]["url"].split(",", 1)[1])
            with Image.open(io.BytesIO(image_bytes)) as picture:
                assert hashlib.sha256(picture.convert("RGB").tobytes()).hexdigest() == self.pixel_hash
        self.usage.append(UsageRecord(call_id=f"synthetic-call-{len(self.usage)}", logical_call_id="synthetic-logical",
                                      model="synthetic-vision", stage="vision_extraction", success=True,
                                      timestamp=datetime(2030, 5, 1, tzinfo=UTC)))
        return {"candidates": [{"amount": amount, "role": role, "currency": "USD", "label": role,
                                 "location": "bottom", "applicable_from": None, "applicable_through": None, "confidence": "1"}
                                for amount, role in (("40.00", "subtotal"), ("3.20", "tax"), ("43.20", "grand_total"))],
                "document_date": None, "due_date": None, "payment_status": "unpaid", "currency": "USD",
                "arithmetic_verified": True, "handwriting": False, "cropped": False, "instruction_detected": False, "warnings": []}


def test_image_relocation_and_lossless_reencoding_preserve_extraction_and_resolver(tmp_path: Path) -> None:
    picture = Image.new("RGB", (240, 90), "white")
    ImageDraw.Draw(picture).text((10, 10), "Subtotal 40.00\nTax 3.20\nTOTAL USD 43.20", fill="black")
    pixels = hashlib.sha256(picture.tobytes()).hexdigest()
    source = event(500, START + timedelta(days=2), None, status="pending", category="groceries", description="Synthetic local receipt")
    data = bundle(events=(source,))
    link = ImageLink(image_id=f"image_{840001}", user_id=source.user_id, request_id=data.requests[0].request_id, related_event_id=source.event_id)
    results = []
    hashes = []
    for directory, compression in (("original", 0), ("relocated with spaces", 9)):
        dataset = tmp_path / directory
        target = dataset / "media" / "images" / f"{link.image_id}.png"
        target.parent.mkdir(parents=True)
        metadata = PngImagePlugin.PngInfo()
        metadata.add_text("Synthetic comment", directory)
        picture.save(target, compress_level=compression, pnginfo=metadata)
        hashes.append(hashlib.sha256(target.read_bytes()).hexdigest())
        relocated = data.model_copy(update={"path": dataset, "images": (link,)})
        gateway = SyntheticVisionGateway(pixels)
        evidence = extract_evidence(relocated, relocated.requests, mode="online", cache_dir=tmp_path / "cache",
                                    client=cast(GroqGateway, gateway))
        assert evidence.resolved_amounts == {source.event_id: D("43.20")}
        assert len(gateway.usage) == 1
        results.append(analyze_request(relocated, relocated.requests[0], evidence).output)
    assert hashes[0] != hashes[1], "Fixture must exercise different file encodings"
    assert results[0] == results[1]


@pytest.mark.parametrize("days", [-1, 61, 91])
def test_independent_validator_rejects_out_of_range_date_despite_consistent_labels(days: int) -> None:
    data = bundle()
    output = analyze_request(data, data.requests[0], EvidenceResult()).output
    forged = output.model_copy(update={"payment_plan": f"{START + timedelta(days=days)}:400",
                                        "affordability_status": "affordable_later", "recommended_payment_method": "wait",
                                        "decision_explanation": "Wait and pay the requested amount on the selected date."})
    checked = validate_decision(data, data.requests[0], EvidenceResult(), forged)
    assert not checked.valid and any("payment_outside_eligible_dates" in error for error in checked.errors)


def test_independent_validator_rejects_forged_safe_installment_schedule() -> None:
    data = rich_bundle()
    output = analyze_request(data, data.requests[0], EvidenceResult()).output
    # The forged plan stays within the floor and sums correctly, but is not offered.
    forged = output.model_copy(update={"payment_plan": f"{START + timedelta(days=1)}:100|{START + timedelta(days=31)}:300",
                                        "affordability_status": "affordable_with_plan", "recommended_payment_method": "installments",
                                        "decision_explanation": "Pay two installments totaling the complete purchase amount."})
    checked = validate_decision(data, data.requests[0], EvidenceResult(), forged)
    assert not checked.valid and any("installments_do_not_match_supplied_option" in error for error in checked.errors)


@pytest.mark.parametrize("action_kind", ["historical", "below_minimum", "mutually_exclusive"])
def test_independent_validator_rejects_forged_actions_after_recomputing_status(action_kind: str) -> None:
    history = tuple(event(month, date(2030, month, 5), "100", category="streaming", description="Streaming plan",
                          flexibility="reducible_or_stoppable", minimum="10") for month in range(1, 5))
    data = bundle(profile("700"), request("500"), history)
    output = analyze_request(data, data.requests[0], EvidenceResult()).output
    latest = history[-1].event_id
    changes = {"historical": f"stop:{history[0].event_id}", "below_minimum": f"reduce_to:{latest}:0",
               "mutually_exclusive": f"stop:{latest}|reduce_to:{latest}:10"}
    forged = output.model_copy(update={"spending_changes_needed": changes[action_kind],
                                        "affordability_status": "affordable_with_plan", "recommended_payment_method": "full_payment",
                                        "payment_plan": f"{START}:500", "decision_explanation": "Adjust flexible spending and complete the full payment today."})
    checked = validate_decision(data, data.requests[0], EvidenceResult(), forged)
    assert not checked.valid


def test_independent_validator_rejects_wrong_total_even_when_balance_is_safe() -> None:
    data = bundle()
    output = analyze_request(data, data.requests[0], EvidenceResult()).output
    forged = output.model_copy(update={"payment_plan": f"{START}:399", "decision_explanation": "Pay the full requested amount now while preserving the balance floor."})
    checked = validate_decision(data, data.requests[0], EvidenceResult(), forged)
    assert not checked.valid and any("full_payment_arithmetic" in error for error in checked.errors)


@pytest.mark.parametrize("factor", [D("2"), D("5"), D("10")])
def test_allowed_spending_reduction_scales_with_currency_units(factor: Decimal) -> None:
    history = tuple(event(month, date(2030, month, 5), "100", category="streaming", description="Streaming plan",
                          flexibility="reducible_or_stoppable", minimum="10") for month in range(1, 5))
    data = bundle(profile("700"), request("500"), history)
    original = analyze_request(data, data.requests[0], EvidenceResult())
    scaled_history = tuple(row.model_copy(update={"amount": cast(Decimal, row.amount) * factor,
                                                   "minimum_allowed_amount": cast(Decimal, row.minimum_allowed_amount) * factor}) for row in history)
    scaled_profile = profile(str(D("700") * factor), floor=str(D("100") * factor))
    scaled = bundle(scaled_profile, request(str(D("500") * factor)), scaled_history)
    transformed = analyze_request(scaled, scaled.requests[0], EvidenceResult())
    assert original.chosen_plan is not None and transformed.chosen_plan is not None
    assert original.chosen_plan.actions[0].action == transformed.chosen_plan.actions[0].action == "reduce_to"
    assert transformed.chosen_plan.actions[0].new_amount == cast(Decimal, original.chosen_plan.actions[0].new_amount) * factor
    assert transformed.output.amount_safe_to_pay == original.output.amount_safe_to_pay * factor
    assert transformed.simulation is not None and original.simulation is not None
    assert transformed.simulation.total_spending_saved == original.simulation.total_spending_saved * factor
    assert validate_decision(scaled, scaled.requests[0], EvidenceResult(), transformed.output).valid


@pytest.mark.parametrize("text", ["Can I afford this purchase?", "¿Puedo permitirme esta compra?", "Apakah saya mampu membeli ini?"])
def test_equivalent_request_language_preserves_structured_decision(text: str) -> None:
    data = rich_bundle()
    original = analyze_request(data, data.requests[0], EvidenceResult())
    translated = data.requests[0].model_copy(update={"request_text": text})
    assert analyze_request(data, translated, EvidenceResult()).output == original.output
