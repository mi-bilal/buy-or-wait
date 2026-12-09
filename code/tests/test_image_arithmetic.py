from __future__ import annotations

from decimal import Decimal

from buy_or_wait.evidence_types import AmountCandidate, AmountRole, DocumentEvidence
from buy_or_wait.image_arithmetic import audit_document


def document(*items: tuple[str, AmountRole, str], partial: bool = False) -> DocumentEvidence:
    return DocumentEvidence(image_id="image_900010", event_id="event_900010", image_sha256="b" * 64,
                            payment_status="partial" if partial else "paid",
                            candidates=tuple(AmountCandidate(amount=Decimal(amount), role=role, label=label, currency="USD") for amount, role, label in items))


def test_subtotal_and_distinct_taxes_validate() -> None:
    doc = document(("100", AmountRole.SUBTOTAL, "Subtotal"), ("9", AmountRole.TAX, "CGST"),
                   ("9", AmountRole.TAX, "SGST"), ("118", AmountRole.GRAND_TOTAL, "Total"))
    assert audit_document(doc) == ()


def test_duplicate_tax_aggregate_not_double_counted() -> None:
    doc = document(("100", AmountRole.SUBTOTAL, "Subtotal"), ("9", AmountRole.TAX, "CGST"),
                   ("9", AmountRole.TAX, "SGST"), ("18", AmountRole.TAX, "Total tax"), ("118", AmountRole.GRAND_TOTAL, "Total"))
    assert audit_document(doc) == ()


def test_explicit_roundoff_supports_rounded_printed_total() -> None:
    doc = document(("100", AmountRole.SUBTOTAL, "Subtotal"), ("8.10", AmountRole.TAX, "Tax"),
                   ("108", AmountRole.GRAND_TOTAL, "Total"), ("0.10", AmountRole.OTHER, "Round off"))
    assert audit_document(doc) == ()


def test_arithmetic_mismatch_requests_escalation() -> None:
    doc = document(("100", AmountRole.SUBTOTAL, "Subtotal"), ("8", AmountRole.TAX, "Tax"),
                   ("180", AmountRole.GRAND_TOTAL, "Total"))
    assert audit_document(doc) == ("arithmetic:subtotal_tax_total_mismatch",)


def test_tender_reconciles_paid_cash() -> None:
    doc = document(("40", AmountRole.TENDER, "Cash"), ("6.50", AmountRole.CHANGE, "Change"),
                   ("33.50", AmountRole.PAID, "Paid"))
    assert audit_document(doc) == ()


def test_tender_mismatch_flagged() -> None:
    doc = document(("40", AmountRole.TENDER, "Cash"), ("6.50", AmountRole.CHANGE, "Change"),
                   ("38.50", AmountRole.GRAND_TOTAL, "Total"))
    assert audit_document(doc) == ("arithmetic:tender_minus_change_mismatch",)


def test_partial_deposit_does_not_need_equal_bill() -> None:
    doc = document(("40", AmountRole.TENDER, "Cash"), ("10", AmountRole.CHANGE, "Change"),
                   ("100", AmountRole.GRAND_TOTAL, "Total"), ("30", AmountRole.PAID, "Paid"), partial=True)
    assert audit_document(doc) == ()


def test_incomplete_line_items_are_not_assumed_complete() -> None:
    doc = document(("7", AmountRole.LINE_ITEM, "Visible item"), ("200", AmountRole.GRAND_TOTAL, "Total"))
    assert audit_document(doc) == ()


def test_unknown_supplement_does_not_manufacture_contradiction() -> None:
    doc = document(("100", AmountRole.SUBTOTAL, "Subtotal"), ("8", AmountRole.TAX, "Tax"),
                   ("110", AmountRole.GRAND_TOTAL, "Total"), ("2", AmountRole.OTHER, "Ambiguous fee"))
    assert audit_document(doc) == ()


def test_explicit_discount_participates_in_arithmetic() -> None:
    doc = document(("100", AmountRole.SUBTOTAL, "Subtotal"), ("8", AmountRole.TAX, "Tax"),
                   ("98", AmountRole.GRAND_TOTAL, "Total"), ("10", AmountRole.OTHER, "Coupon discount"))
    assert audit_document(doc) == ()


def test_unknown_duplicate_taxes_do_not_imply_independence() -> None:
    doc = document(("100", AmountRole.SUBTOTAL, "Subtotal"), ("8", AmountRole.TAX, ""),
                   ("4", AmountRole.TAX, ""), ("108", AmountRole.GRAND_TOTAL, "Total"))
    assert audit_document(doc) == ()


def test_fiscally_impossible_roles_flagged() -> None:
    doc = document(("120", AmountRole.NET_PAY, "Net"), ("100", AmountRole.GROSS_PAY, "Gross"),
                   ("80", AmountRole.BEFORE_DUE, "Before due"), ("70", AmountRole.AFTER_DUE, "After due"))
    assert audit_document(doc) == ("arithmetic:after_due_amount_lower_than_before_due", "arithmetic:net_pay_exceeds_gross_pay")
