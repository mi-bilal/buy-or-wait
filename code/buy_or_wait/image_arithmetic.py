"""Independent Decimal checks of explicit document arithmetic relationships.

Absence of a relationship is not proof of correctness. Checks report only a
contradiction when the document exposes enough operands to form that relationship.
Printed rounding and duplicate aggregate/component tax rows are handled explicitly.
"""
from __future__ import annotations

import re
from decimal import ROUND_HALF_UP, Decimal

from .evidence_types import AmountCandidate, AmountRole, DocumentEvidence

_CENT = Decimal("0.01")
_MIN_CONFIDENCE = Decimal("0.85")
_ROUNDING = re.compile(r"round(?:ing|ed|\s*off)?|pembulatan", re.I)
_DISCOUNT = re.compile(r"discount|rebate|coupon|diskon|potongan", re.I)
_AGGREGATE_TAX = re.compile(r"total\s*(?:tax|gst|vat)|(?:tax|gst|vat)\s*total", re.I)
_SUPPLEMENT = re.compile(r"service\s*(?:fee|charge)|delivery|shipping|surcharge|tip|gratuity", re.I)


def _unique(candidates: tuple[AmountCandidate, ...], role: AmountRole) -> list[AmountCandidate]:
    found: dict[tuple[Decimal, str, str], AmountCandidate] = {}
    for candidate in candidates:
        if candidate.role == role and candidate.confidence >= _MIN_CONFIDENCE:
            key = (candidate.amount, candidate.label.casefold().strip(), candidate.location.casefold().strip())
            found[key] = candidate
    return list(found.values())


def _one_amount(candidates: list[AmountCandidate]) -> Decimal | None:
    amounts = {candidate.amount for candidate in candidates}
    return next(iter(amounts)) if len(amounts) == 1 else None


def _currency_consistent(candidates: list[AmountCandidate]) -> bool:
    currencies = {candidate.currency for candidate in candidates if candidate.currency is not None}
    return len(currencies) <= 1


def _rounds_to(expected: Decimal, actual: Decimal, rounding: list[AmountCandidate]) -> bool:
    expected = expected.quantize(_CENT, rounding=ROUND_HALF_UP)
    actual = actual.quantize(_CENT, rounding=ROUND_HALF_UP)
    if abs(expected - actual) <= _CENT:
        return True
    # Candidate amounts are unsigned; an explicitly printed round-off entry
    # supplies the magnitude while the total supplies the direction.
    return any(abs(abs(expected - actual) - adjustment.amount) <= _CENT for adjustment in rounding)


def audit_document(document: DocumentEvidence) -> tuple[str, ...]:
    """Return stable contradiction codes, never a corrected or invented amount."""
    warnings: list[str] = []
    totals = _unique(document.candidates, AmountRole.GRAND_TOTAL)
    paid = _unique(document.candidates, AmountRole.PAID)
    tenders = _unique(document.candidates, AmountRole.TENDER)
    changes = _unique(document.candidates, AmountRole.CHANGE)
    subtotals = _unique(document.candidates, AmountRole.SUBTOTAL)
    taxes = _unique(document.candidates, AmountRole.TAX)
    other = _unique(document.candidates, AmountRole.OTHER)
    rounding = [candidate for candidate in other if _ROUNDING.search(candidate.label)]
    discounts = [candidate for candidate in other if _DISCOUNT.search(candidate.label)]
    supplements = [candidate for candidate in other if _SUPPLEMENT.search(candidate.label)]
    unexplained = [candidate for candidate in other if candidate not in (*rounding, *discounts, *supplements)]
    total = _one_amount(totals)

    tender, change = _one_amount(tenders), _one_amount(changes)
    # With a partial payment, tender/change reconcile paid cash, not the full bill.
    target = _one_amount(paid) if paid else total if document.payment_status != "partial" else None
    if tender is not None and change is not None:
        if change > tender:
            warnings.append("arithmetic:change_exceeds_tender")
        elif target is not None and _currency_consistent([*tenders, *changes, *(paid or totals)]):
            if not _rounds_to(tender - change, target, rounding):
                warnings.append("arithmetic:tender_minus_change_mismatch")

    subtotal = _one_amount(subtotals)
    if subtotal is not None and total is not None and taxes and not unexplained:
        aggregate = [candidate for candidate in taxes if _AGGREGATE_TAX.search(candidate.label)]
        components = aggregate if aggregate else taxes
        # Multiple unlabelled taxes may be duplicates; do not assume independence.
        unique_labels = {candidate.label.casefold().strip() for candidate in components}
        distinct_taxes = len(components) == 1 or ("" not in unique_labels and len(unique_labels) == len(components))
        if distinct_taxes and _currency_consistent([*subtotals, *totals, *components, *discounts, *supplements]):
            expected = subtotal + sum((candidate.amount for candidate in components), Decimal(0))
            expected += sum((candidate.amount for candidate in supplements), Decimal(0))
            expected -= sum((candidate.amount for candidate in discounts), Decimal(0))
            if not _rounds_to(expected, total, rounding):
                warnings.append("arithmetic:subtotal_tax_total_mismatch")

    before = _one_amount(_unique(document.candidates, AmountRole.BEFORE_DUE))
    after = _one_amount(_unique(document.candidates, AmountRole.AFTER_DUE))
    if before is not None and after is not None and after < before:
        warnings.append("arithmetic:after_due_amount_lower_than_before_due")

    net = _one_amount(_unique(document.candidates, AmountRole.NET_PAY))
    gross = _one_amount(_unique(document.candidates, AmountRole.GROSS_PAY))
    if net is not None and gross is not None and net > gross:
        warnings.append("arithmetic:net_pay_exceeds_gross_pay")

    return tuple(warnings)
