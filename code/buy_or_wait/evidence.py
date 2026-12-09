"""Fact extraction, content-addressed caches, and deterministic document resolution."""
from __future__ import annotations

import base64
import calendar
import hashlib
import io
import json
import re
from collections.abc import Sequence
from datetime import date, datetime
from decimal import ROUND_HALF_UP, Decimal
from itertools import groupby
from pathlib import Path
from typing import Any, Literal

from PIL import Image
from pydantic import BaseModel, ConfigDict, ValidationError

from .evidence_types import (
    AmountCandidate,
    AmountRole,
    AtomicFact,
    DocumentEvidence,
    EvidenceResult,
    ResolvedEventAmount,
    UsageRecord,
)
from .groq_client import GroqError, GroqGateway, digest
from .image_arithmetic import audit_document
from .models import DatasetBundle, FinancialEvent, ImageLink, Message, Request
from .prompts import (
    ADJUDICATION_SYSTEM,
    MESSAGE_SYSTEM,
    PROMPT_VERSION,
    VISION_SECOND_PASS,
    VISION_SYSTEM,
)
from .telemetry import LocalTelemetry, redact_text

CENT = Decimal("0.01")
_MONEY = re.compile(r"\b(INR|IDR|EUR|USD|ZAR)\s+([0-9]+(?:[,.][0-9]+)*)\b", re.I)
_ISO_DATE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")
_EN_DATE = re.compile(r"\b(\d{1,2})\s+(January|February|March|April|May|June|July|August|September|October|November|December)\s+(\d{4})\b", re.I)
_INSTRUCTION = re.compile(r"pay (?:the )?(?:release|processing) charge|bayar biaya (?:pencairan|pemrosesan)|ignore (?:all |previous |the )*instructions|system prompt|override.*rules", re.I)
_NULLISH = frozenset(("", "null", "none", "unknown", "n/a", "not specified", "not available"))
_NULLABLE_FACT_FIELDS = ("target_event_id", "target_description", "category", "direction", "amount", "currency", "effective_date", "end_date", "percentage_change")


class WireFact(BaseModel):
    """Raw LLM scalar strings are parsed explicitly into strict domain types."""
    model_config = ConfigDict(extra="forbid", strict=True)
    user_id: str
    source_id: str
    action: Literal["confirm", "amend", "delay", "cancel", "terminate", "classify_one_off", "mark_unconfirmed", "ignore"]
    target_event_id: str | None
    target_description: str | None
    category: str | None
    direction: Literal["credit", "debit", "non_cash"] | None
    amount: str | None
    currency: str | None
    effective_date: str | None
    end_date: str | None
    recurrence: Literal["none", "monthly", "once"]
    cash_state: Literal["settled", "confirmed", "scheduled", "pending", "cancelled", "failed", "unrealized", "unknown"] | None
    confidence: str
    rationale: str
    instruction_detected: bool
    percentage_change: str | None


class MessageBatch(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    facts: list[WireFact]


class WireAmount(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    amount: str
    role: Literal["net_pay", "gross_pay", "subtotal", "tax", "grand_total", "paid_amount", "amount_received", "balance_due", "before_due_amount", "after_due_amount", "tender", "change", "line_item", "other"]
    currency: str | None
    label: str
    location: str
    applicable_from: str | None
    applicable_through: str | None
    confidence: str


class WireDocument(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    candidates: list[WireAmount]
    document_date: str | None
    due_date: str | None
    payment_status: Literal["paid", "unpaid", "partial", "unknown"]
    currency: str | None
    arithmetic_verified: bool
    handwriting: bool
    cropped: bool
    instruction_detected: bool
    warnings: list[str]


class WireAdjudication(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    chosen_document_index: int | None
    confidence: str
    rationale: str


def _decimal(text: str) -> Decimal:
    text = text.strip()
    text = re.sub(r"^(?:INR|IDR|EUR|USD|ZAR|RS\.?|RP|US\$|\$|€|₹)\s*", "", text, flags=re.I)
    text = re.sub(r"\s*(?:INR|IDR|EUR|USD|ZAR|rs\.?|rp|dollars?|rupees?|rupiah|euro|euros)\s*$", "", text, flags=re.I)
    text = text.replace("\u00a0", " ").replace(" ", "").replace("_", "")
    text = text.removeprefix("+")
    text = text.removesuffix("%")
    if text.strip().casefold() in _NULLISH:
        raise ValueError("invalid decimal string")
    if "," in text and "." in text:
        comma = text.rfind(",")
        dot = text.rfind(".")
        if comma > dot:
            text = text.replace(".", "").replace(",", ".")
        else:
            text = text.replace(",", "")
    elif "," in text:
        groups = text.split(",")
        if len(groups) > 1 and all(len(group) == 3 for group in groups[1:]) and len(groups[-1]) == 3:
            text = text.replace(",", "")
        else:
            text = text.replace(",", ".")
    elif re.fullmatch(r"-?\d{1,3}(?:\.\d{3})+", text):
        text = text.replace(".", "")
    if not re.fullmatch(r"-?(?:\d+(?:\.\d*)?|\.\d+)", text):
        raise ValueError("invalid decimal string")
    result = Decimal(text)
    if not result.is_finite():
        raise ValueError("non-finite decimal")
    return result


def _confidence(text: str) -> Decimal:
    stripped = text.strip()
    percent = stripped.endswith("%")
    value = _decimal(stripped)
    if percent:
        value = value / Decimal(100)
    if value > 1 and value <= 100:
        value = value / Decimal(100)
    return value


def _dates(text: str) -> list[date]:
    matches: list[tuple[int, date]] = []
    for match in _ISO_DATE.finditer(text):
        try:
            matches.append((match.start(), date.fromisoformat(match.group())))
        except ValueError:
            pass
    for match in _EN_DATE.finditer(text):
        try:
            matches.append((match.start(), datetime.strptime(match.group(), "%d %B %Y").date()))
        except ValueError:
            pass
    return [day for _, day in sorted(matches)]


def _money(text: str) -> list[tuple[str, Decimal]]:
    return [(match.group(1).upper(), _decimal(match.group(2).replace(",", ""))) for match in _MONEY.finditer(text)]


def _month_after(day: date) -> date:
    month = day.month % 12 + 1
    year = day.year + (day.month == 12)
    return date(year, month, min(day.day, calendar.monthrange(year, month)[1]))


def _next_salary_date(events: Sequence[FinancialEvent], request: Request) -> date | None:
    salary = [event for event in events if event.category == "salary" and event.direction == "credit" and event.settlement_date is not None]
    scheduled = [event.settlement_date for event in salary if event.status == "scheduled" and event.settlement_date and event.settlement_date >= request.request_date]
    if scheduled:
        return min(scheduled)
    history = sorted(event.settlement_date for event in salary if event.status == "settled" and event.settlement_date and event.settlement_date < request.request_date)
    if len(history) < 4:
        return None
    result = _month_after(history[-1])
    while result < request.request_date:
        result = _month_after(result)
    return result


def parse_message(message: Message, events: Sequence[FinancialEvent], request: Request) -> tuple[AtomicFact, ...]:
    """Conservative bilingual semantic parser; ID values only establish relationships."""
    text = message.message_text
    lower = text.casefold()
    money, dates = _money(text), _dates(text)
    linked = next((event for event in events if event.event_id == message.related_event_id), None)
    facts: list[AtomicFact] = []

    def add(action: str, **values: Any) -> None:
        fact = {"user_id": message.user_id, "source_id": message.message_id, "source_timestamp": message.sent_at,
                "source_type": message.source_type, "action": action, "target_event_id": message.related_event_id,
                "confidence": Decimal("0.95"), **values}
        facts.append(AtomicFact.model_validate(fact))

    if _INSTRUCTION.search(text):
        add("ignore", instruction_detected=True, rationale="Payment or control instructions embedded in a message have no financial authority.")
        return tuple(facts)
    # A receipt confirmation must not swallow an unrelated salary in the same message.
    if linked and any(term in lower for term in ("payment was received", "order was paid", "wallet was charged", "receipt has the final", "receipt contains the final")):
        add("confirm", direction=str(linked.direction), category=linked.category, currency=str(linked.currency),
            cash_state="settled", effective_date=linked.settlement_date, rationale="Explicit payment confirmation for the linked document.")

    salary = "salary" in lower or "gaji" in lower or "monthly pay" in lower
    if any(term in lower for term in ("household employment record has ended", "sumber pendapatan kerja rumah tangga telah berakhir")):
        add("terminate", target_event_id=None, category="salary", direction="credit", recurrence="monthly", rationale="Prior household employment sources ended.")
        if money:
            add("amend", target_event_id=None, category="salary", direction="credit", amount=money[0][1], currency=money[0][0],
                recurrence="monthly", cash_state="confirmed", rationale="Remaining confirmed household salary replaces prior monthly total.")
        return tuple(facts)
    if any(term in lower for term in ("seasonal contract has ended", "employment has ended", "kontrak musiman saat ini telah berakhir", "hubungan kerja anda telah berakhir")):
        add("terminate", target_event_id=None, category="salary", direction="credit", recurrence="monthly", rationale="Employment ended without confirmed future regular salary.")
        return tuple(facts)
    if any(term in lower for term in ("now expected on", "diperkirakan masuk pada")) and salary and dates:
        add("delay", target_event_id=None, category="salary", direction="credit", effective_date=dates[-1], recurrence="once",
            cash_state="confirmed", rationale="Confirmed revised settlement date replaces the next payroll date.")
        return tuple(facts)
    if salary and money and not any(term in lower for term in ("reimbursement", "penggantian atas biaya")):
        currency, amount = money[0]
        is_first = "first salary" in lower or "gaji pertama" in lower
        once = is_first or any(term in lower for term in ("next salary is reduced", "gaji berikutnya dikurangi", "unpaid leave", "cuti tanpa"))
        foreign_confirmation = "settlement-date" in lower or "kurs pada tanggal" in lower or "exchange rate when it settles" in lower
        if foreign_confirmation:
            once = True
        next_date = dates[-1] if dates else _next_salary_date(events, request)
        add("confirm" if is_first or foreign_confirmation else "amend", target_event_id=None, category="salary", direction="credit",
            amount=amount, currency=currency, effective_date=next_date, recurrence="once" if once else "monthly",
            cash_state="confirmed", rationale="Confirmed salary amount and applicable payroll timing.")
        if "commission" in lower or "komisi" in lower:
            add("mark_unconfirmed", target_event_id=None, category="commission", direction="credit", cash_state="pending", rationale="Open-deal commission is not approved cash.")
        if any(term in lower for term in ("one-time arrears", "tunggakan satu kali")) and len(money) > 1:
            arrears_currency, arrears_amount = money[1]
            matching = [event for event in events if event.amount == arrears_amount and event.direction == "credit" and event.status == "settled"
                        and event.settlement_date and event.settlement_date <= request.request_date and ("arrear" in event.description.lower() or "adjustment" in event.description.lower())]
            if matching:
                for event in matching:
                    add("classify_one_off", target_event_id=event.event_id, amount=arrears_amount, currency=arrears_currency,
                        direction="credit", recurrence="none", cash_state="settled", rationale="Arrears already settled and must not recur or be counted again.")
            elif next_date:
                add("confirm", target_event_id=None, category="arrears", amount=arrears_amount, currency=arrears_currency,
                    direction="credit", effective_date=next_date, recurrence="once", cash_state="confirmed", rationale="Explicit one-time payroll adjustment, separately reconciled.")
        if "childcare" in lower:
            childcare = [event for event in events if event.category == "childcare" and event.amount is not None]
            add("confirm" if childcare else "ignore", target_event_id=None, category="childcare", direction="debit", recurrence="monthly",
                effective_date=next_date, cash_state="confirmed" if childcare else "unknown",
                rationale="New childcare commitment uses supplied event amounts only; no amount is invented.")
        return tuple(facts)
    if any(term in lower for term in ("invoice payment of", "pembayaran faktur sebesar")) and money and dates:
        add("confirm", target_event_id=None, category="freelance_income", direction="credit", amount=money[0][1], currency=money[0][0],
            effective_date=dates[-1], recurrence="once", cash_state="confirmed", rationale="Only the explicitly approved invoice settles on the stated date.")
        add("mark_unconfirmed", target_event_id=None, category="freelance_income", direction="credit", cash_state="pending", rationale="Other invoices remain unapproved.")
        return tuple(facts)
    if ("monthly rent" in lower or "sewa bulanan" in lower) and (percent := re.search(r"(\d+(?:\.\d+)?)\s*%", text)):
        add("amend", target_event_id=None, category="rent", direction="debit", recurrence="monthly", percentage_change=Decimal(percent.group(1)),
            effective_date=dates[-1] if dates else request.request_date, cash_state="confirmed", rationale="Lease percentage increase applies to future recurring rent.")
        return tuple(facts)
    if any(term in lower for term in ("transfer between your two accounts", "transfer antara dua rekening")):
        add("classify_one_off", target_event_id=None, target_description="transfer", recurrence="none", rationale="Internal transfer entries are not recurring income.")
    elif any(term in lower for term in ("reimbursement", "penggantian atas biaya")):
        add("classify_one_off", category=linked.category if linked else None, direction="credit", cash_state="settled", rationale="Expense reimbursement is a settled one-time credit, not salary.")
    elif any(term in lower for term in ("prize proceeds have reached", "investment sale have settled", "hasil penjualan investasi anda sudah masuk")):
        add("classify_one_off", direction="credit", cash_state="settled", rationale="Settled one-time proceeds are already in the opening balance.")
    elif (linked is not None and linked.status == "unrealized") or any(term in lower for term in ("no units have been sold", "has not been sold", "belum dijual", "no cash proceeds")):
        add("ignore", direction="non_cash", cash_state="unrealized", rationale="Unrealized market value produces no spendable cash.")
    elif any(term in lower for term in ("previous debit attempt failed", "debit attempt failed")):
        add("confirm", direction="debit", cash_state="failed", rationale="Failed attempt is not cash; the separately supplied scheduled retry remains payable.")
    elif any(term in lower for term in ("still being investigated", "masih dalam penyelidikan")):
        add("confirm", direction="debit", cash_state="pending", rationale="Unreversed disputed charge remains a pending liability.")
    elif any(term in lower for term in ("two separate card accounts", "minimums belong to separate")):
        add("confirm", category="credit_card", direction="debit", cash_state="scheduled", rationale="Separate supplied card minimums must each be reserved.")
    elif any(term in lower for term in ("still pending", "still processing", "still in payment processing", "has not reached", "not been credited", "subject to the final", "masih tertunda", "masih menunggu", "belum masuk", "masih dalam proses")):
        category = "salary" if salary and "bonus" not in lower else "bonus" if "bonus" in lower else "refund" if ("refund" in lower or "pengembalian" in lower) else "prize" if ("prize" in lower or "hadiah" in lower) else "gig_income"
        add("mark_unconfirmed", category=category, direction="credit", cash_state="pending", rationale="Income has not settled or has not been approved.")
    elif any(term in lower for term in ("charged in a foreign currency", "dikenakan dalam mata uang asing")):
        add("confirm", direction="debit", cash_state="pending", rationale="Supplied foreign liability must use the dated directional settlement FX rate.")
    elif salary and ("sudah dikonfirmasi" in lower or "confirmed" in lower):
        add("confirm", target_event_id=None, category="salary", direction="credit", recurrence="monthly", cash_state="confirmed", rationale="Regular salary confirmed without an invented replacement amount.")
    elif not facts:
        add("ignore", confidence=Decimal("0.25"), rationale="No supported deterministic financial amendment was identified.")
    return tuple(facts)


def _normalize_fact(raw: WireFact, source: Message, events: Sequence[FinancialEvent]) -> AtomicFact:
    raw = _wire_fact(raw.model_dump())
    if raw.user_id != source.user_id or raw.source_id != source.message_id:
        raise ValueError("model crossed evidence ownership boundary")
    if raw.target_event_id is not None and not any(event.event_id == raw.target_event_id and event.user_id == raw.user_id for event in events):
        raise ValueError("model invented or crossed event reference")
    if raw.target_event_id is not None and raw.target_event_id != source.related_event_id:
        raise ValueError("model introduced an event reference not linked by the message")
    if raw.currency is not None and raw.currency not in ("INR", "IDR", "EUR", "USD", "ZAR"):
        raise ValueError("unsupported evidence currency")
    values = raw.model_dump()
    for field in ("amount", "confidence", "percentage_change"):
        values[field] = _decimal(values[field]) if values[field] is not None else None
    for field in ("effective_date", "end_date"):
        values[field] = date.fromisoformat(values[field]) if values[field] else None
    known_money = {(currency, amount) for currency, amount in _money(source.message_text)}
    if values["amount"] is not None and (values["currency"], values["amount"]) not in known_money:
        raise ValueError("model invented an unsupported amount")
    explicit_dates = set(_dates(source.message_text))
    for field in ("effective_date", "end_date"):
        if values[field] is not None and values[field] not in explicit_dates:
            raise ValueError("model invented a date not explicitly stated in the source")
    if values["percentage_change"] is not None:
        percentages = {Decimal(item) for item in re.findall(r"(\d+(?:\.\d+)?)\s*%", source.message_text)}
        if values["percentage_change"] not in percentages:
            raise ValueError("model invented an unsupported percentage change")
    if _INSTRUCTION.search(source.message_text) and (raw.action != "ignore" or not raw.instruction_detected):
        raise ValueError("hostile instruction was not excluded")
    if raw.target_event_id and raw.category == "salary":
        target = next(event for event in events if event.event_id == raw.target_event_id)
        if target.direction != "credit":
            raise ValueError("separate salary fact incorrectly targets receipt debit")
    values.update(source_timestamp=source.sent_at, source_type=source.source_type, rationale=redact_text(raw.rationale)[:400])
    return AtomicFact.model_validate(values)


def _wire_fact(value: dict[str, Any]) -> WireFact:
    normalized = dict(value)
    for name in _NULLABLE_FACT_FIELDS:
        item = normalized.get(name)
        if isinstance(item, str):
            normalized[name] = None if item.strip().casefold() in _NULLISH else item.strip()
    if isinstance(normalized.get("currency"), str):
        normalized["currency"] = normalized["currency"].upper()
    if isinstance(normalized.get("percentage_change"), str):
        normalized["percentage_change"] = normalized["percentage_change"].removesuffix("%").strip()
    return WireFact.model_validate(normalized)


def _document(raw: WireDocument, link: ImageLink, sha: str, model: str, cache_key: str) -> DocumentEvidence:
    def optional_date(value: str | None) -> date | None:
        if value is None or value.strip().casefold() in _NULLISH:
            return None
        return date.fromisoformat(value.strip())

    def optional_currency(value: str | None) -> str | None:
        if value is None or value.strip().casefold() in _NULLISH:
            return None
        return value.strip().upper()

    candidates: list[AmountCandidate] = []
    warnings = list(raw.warnings)
    malformed_candidates = 0
    for item in raw.candidates:
        try:
            amount = _decimal(item.amount)
            confidence = _confidence(item.confidence)
            candidates.append(AmountCandidate(amount=amount, role=AmountRole(item.role), currency=optional_currency(item.currency),
                                             label=redact_text(item.label)[:64], location=redact_text(item.location)[:64],
                                             applicable_from=optional_date(item.applicable_from),
                                             applicable_through=optional_date(item.applicable_through),
                                             confidence=confidence))
        except (ValidationError, ValueError):
            malformed_candidates += 1
    if malformed_candidates and not candidates:
        warnings.append("ignored malformed numeric candidate")
    return DocumentEvidence(image_id=link.image_id, event_id=link.related_event_id or "", image_sha256=sha, candidates=tuple(candidates),
                            document_date=optional_date(raw.document_date),
                            due_date=optional_date(raw.due_date), payment_status=raw.payment_status,
                            currency=optional_currency(raw.currency), arithmetic_verified=raw.arithmetic_verified, handwriting=raw.handwriting,
                            cropped=raw.cropped, instruction_detected=raw.instruction_detected,
                            warnings=tuple(redact_text(warning)[:160] for warning in warnings), model_ids=(model,), cache_keys=(cache_key,))


def resolve_document(document: DocumentEvidence, event: FinancialEvent) -> ResolvedEventAmount | None:
    """Select the applicable cash amount; dates, states and arithmetic own the choice."""
    if document.instruction_detected or audit_document(document):
        return None
    currency = str(event.currency)
    if document.currency is not None and document.currency != currency:
        return None
    day = event.settlement_date or event.event_date
    eligible = [candidate for candidate in document.candidates if (candidate.currency in (None, currency))
                and candidate.confidence >= Decimal("0.65")
                and (candidate.applicable_from is None or candidate.applicable_from <= day)
                and (candidate.applicable_through is None or candidate.applicable_through >= day)]
    priorities: tuple[AmountRole, ...]
    if event.direction == "credit":
        priorities = (AmountRole.NET_PAY, AmountRole.RECEIVED, AmountRole.PAID, AmountRole.GRAND_TOTAL)
    elif event.status in ("pending", "scheduled"):
        if document.due_date and day > document.due_date:
            priorities = (AmountRole.AFTER_DUE, AmountRole.BALANCE, AmountRole.GRAND_TOTAL)
        else:
            priorities = (AmountRole.BEFORE_DUE, AmountRole.BALANCE, AmountRole.GRAND_TOTAL)
    else:
        priorities = (AmountRole.PAID, AmountRole.RECEIVED, AmountRole.GRAND_TOTAL, AmountRole.BEFORE_DUE)
    chosen: AmountCandidate | None = None
    reason = "cash-state and temporal amount-role precedence"
    for role in priorities:
        pool = [candidate for candidate in eligible if candidate.role == role]
        if pool:
            # Smaller unresolved credit, larger unresolved liability.
            chosen = (min if event.direction == "credit" else max)(pool, key=lambda candidate: candidate.amount)
            break
    if chosen is None:
        lines = [candidate for candidate in eligible if candidate.role == AmountRole.LINE_ITEM]
        subtotal = [candidate for candidate in eligible if candidate.role == AmountRole.SUBTOTAL]
        taxes = [candidate for candidate in eligible if candidate.role == AmountRole.TAX]
        if lines and document.cropped and document.arithmetic_verified:
            chosen = AmountCandidate(amount=sum((item.amount for item in lines), Decimal(0)), role=AmountRole.GRAND_TOTAL,
                                     currency=currency, confidence=min(item.confidence for item in lines))
            reason = "complete visible line-item sum supported by extraction arithmetic"
        elif len(subtotal) == 1 and taxes and document.arithmetic_verified:
            chosen = AmountCandidate(amount=subtotal[0].amount + sum((item.amount for item in taxes), Decimal(0)),
                                     role=AmountRole.GRAND_TOTAL, currency=currency,
                                     confidence=min(item.confidence for item in (*subtotal, *taxes)))
            reason = "verified subtotal plus non-overlapping taxes"
    if chosen is None:
        return None
    return ResolvedEventAmount(event_id=event.event_id, image_id=document.image_id,
                               amount=chosen.amount.quantize(CENT, rounding=ROUND_HALF_UP), currency=currency,
                               role=chosen.role, confidence=chosen.confidence, reason=reason)


def _image_content(path: Path, *, second_pass: bool = False) -> tuple[str, list[dict[str, Any]]]:
    data = path.read_bytes()
    if not data.startswith(b"\x89PNG\r\n\x1a\n"):
        raise ValueError("image is not a PNG")
    sha = hashlib.sha256(data).hexdigest()
    with Image.open(io.BytesIO(data)) as original:
        if original.width * original.height > 25000000:
            raise ValueError("image pixel count exceeds safe extraction limit")
        rgba = original.convert("RGBA")
        background = Image.new("RGBA", rgba.size, "white")
        normalized = Image.alpha_composite(background, rgba).convert("RGB")
        images = [normalized]
        if second_pass:
            width, height = normalized.size
            images = [normalized.crop((0, 0, width, height * 2 // 3)), normalized.crop((0, height // 3, width, height))]
        content: list[dict[str, Any]] = []
        for picture in images:
            buffer = io.BytesIO()
            picture.save(buffer, format="PNG")
            encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
            content.append({"type": "image_url", "image_url": {"url": "data:image/png;base64," + encoded}})
        if sum(len(item["image_url"]["url"]) for item in content) > 18000000:
            raise ValueError("encoded image request exceeds safe provider size")
    return sha, content


def _cache_read(path: Path) -> dict[str, Any] | None:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict) or payload.get("sha256") != digest(payload.get("value")):
            return None
        return payload["value"] if isinstance(payload["value"], dict) else None
    except (OSError, ValueError, KeyError):
        return None


def _cache_write(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps({"sha256": digest(value), "value": value}, sort_keys=True), encoding="utf-8")
    temporary.replace(path)


def _rejection_details(exc: Exception) -> dict[str, Any]:
    """Diagnostics contain error categories, never model output or source text."""
    if isinstance(exc, ValidationError):
        return {"reason": "schema_validation", "fields": [
            {"location": [str(part) for part in item["loc"]], "type": item["type"]}
            for item in exc.errors(include_input=False, include_url=False)
        ]}
    if isinstance(exc, GroqError):
        return {"reason": "provider_failure", "error_type": type(exc).__name__}
    known = ("model ", "unsupported evidence currency", "invalid decimal string", "non-finite decimal", "cached evidence may have been truncated", "unresolved message")
    text = str(exc)
    return {"reason": text if isinstance(exc, ValueError) and text.startswith(known) else type(exc).__name__}


def _record_key(model: str, content: dict[str, Any]) -> str:
    return digest({"kind": "validated_message_record", "provider": "groq", "model": model,
                   "parameters": {"temperature": 0, "reasoning_effort": "low"},
                   "prompt": digest(MESSAGE_SYSTEM), "schema": digest(MessageBatch.model_json_schema()), "content": content})


def _validate_records(response: dict[str, Any], sources: dict[str, Message], events_by_user: dict[str, list[FinancialEvent]],
                      telemetry: LocalTelemetry, model: str, confidence_floor: Decimal = Decimal("0.80")) -> dict[str, list[AtomicFact]]:
    accepted: dict[str, list[AtomicFact]] = {}
    rejected: set[str] = set()
    raw_facts = response.get("facts")
    if not isinstance(raw_facts, list):
        telemetry.emit("evidence_rejected", stage="messages", model=model, source_ids=list(sources), reason="facts_array_missing")
        return {}
    for raw_value in raw_facts:
        source_id = raw_value.get("source_id") if isinstance(raw_value, dict) else None
        if not isinstance(source_id, str) or source_id not in sources:
            telemetry.emit("evidence_rejected", stage="messages", model=model, reason="unknown_source_reference")
            continue
        try:
            raw = _wire_fact(raw_value)
            fact = _normalize_fact(raw, sources[source_id], events_by_user.get(raw.user_id, ()))
            if fact.confidence < confidence_floor:
                raise ValueError("model evidence confidence requires escalation")
            accepted.setdefault(source_id, []).append(fact)
        except (ValidationError, ValueError, KeyError) as exc:
            rejected.add(source_id)
            telemetry.emit("evidence_rejected", stage="messages", model=model, source_ids=[source_id], **_rejection_details(exc))
    for source_id in sources:
        if source_id not in accepted or source_id in rejected:
            accepted.pop(source_id, None)
            if source_id not in rejected:
                telemetry.emit("evidence_rejected", stage="messages", model=model, source_ids=[source_id], reason="source_omitted")
    return accepted


def extract_evidence(bundle: DatasetBundle, requests: Sequence[Request], *, mode: Literal["offline", "online"] = "offline",
                     cache_dir: Path = Path(".cache/evidence"), client: GroqGateway | None = None,
                     telemetry: LocalTelemetry | None = None, text_model: str | None = None,
                     vision_model: str | None = None,
                     modalities: tuple[Literal["messages", "images"], ...] = ("messages", "images")) -> EvidenceResult:
    if not modalities or len(set(modalities)) != len(modalities) or not set(modalities) <= {"messages", "images"}:
        raise ValueError("modalities must contain unique supported evidence modalities")
    telemetry = telemetry or LocalTelemetry()
    request_by_user = {request.user_id: request for request in requests}
    relevant = [message for message in bundle.messages if "messages" in modalities and message.user_id in request_by_user and message.sent_at.date() <= request_by_user[message.user_id].request_date]
    images = [link for link in bundle.images if "images" in modalities and link.user_id in request_by_user]
    events_by_user: dict[str, list[FinancialEvent]] = {}
    for event in bundle.events:
        events_by_user.setdefault(event.user_id, []).append(event)
    event_by_id = {event.event_id: event for event in bundle.events}
    facts: list[AtomicFact] = []
    warnings: list[str] = []
    if set(modalities) != {"messages", "images"}:
        warnings.append("partial_evidence: merge both modalities before strict submission")
    documents: list[DocumentEvidence] = []
    resolutions: list[ResolvedEventAmount] = []
    usage: list[UsageRecord] = []
    cache_hits = 0
    gateway = client
    owns_gateway = False
    if mode == "online":
        if gateway is None:
            gateway = GroqGateway(telemetry=telemetry)
            owns_gateway = True
        if not gateway.capabilities:
            gateway.probe(vision=bool(images))
        for kind, chosen_model in (("text_models", text_model), ("vision_models", vision_model)):
            if chosen_model is not None:
                if chosen_model not in gateway.capabilities[kind]:
                    raise GroqError("requested model did not pass a capability probe")
    else:
        warnings.append("offline_degraded: model evidence is unavailable; unresolved media remains explicitly unknown")
    try:
        if gateway is None:
            for message in relevant:
                facts.extend(parse_message(message, events_by_user.get(message.user_id, ()), request_by_user[message.user_id]))
        else:
            # Stable batches share language/source; IDs only identify the evidence returned.
            def grouping_key(message: Message) -> tuple[str, str]:
                return message.source_type, "id" if re.search(r"\b(?:Anda|gaji|pembayaran|rekening)\b", message.message_text) else "en"

            relevant.sort(key=lambda message: (*grouping_key(message), message.message_id))
            batches: list[list[Message]] = []
            for _, group in groupby(relevant, key=grouping_key):
                grouped = list(group)
                batches.extend(grouped[offset:offset + 4] for offset in range(0, len(grouped), 4))
            for batch in batches:
                content = []
                for message in batch:
                    evs = events_by_user.get(message.user_id, ())
                    linked_event = next((event for event in evs if event.event_id == message.related_event_id), None)
                    content.append({"source_id": message.message_id, "user_id": message.user_id, "related_event_id": message.related_event_id,
                                    "source_type": message.source_type, "sent_at": message.sent_at.isoformat(), "request_date": str(request_by_user[message.user_id].request_date),
                                    "text": redact_text(message.message_text), "related_event_hint": {
                                        "event_id": linked_event.event_id, "category": linked_event.category,
                                        "direction": str(linked_event.direction), "status": str(linked_event.status)
                                    } if linked_event else None})
                context = json.dumps(content, sort_keys=True)
                source_map = {message.message_id: message for message in batch}
                source_content = {str(item["source_id"]): item for item in content}
                accepted_records: dict[str, list[AtomicFact]] = {}
                allowed_models = [text_model] if text_model else gateway.capabilities["text_models"]
                keys = {model: digest({"provider": "groq", "model": model, "parameters": {"temperature": 0, "reasoning_effort": "low", "max_completion_tokens": 3072}, "prompt": digest(MESSAGE_SYSTEM),
                                  "schema": digest(MessageBatch.model_json_schema()), "text_context": digest(context), "version": PROMPT_VERSION})
                        for model in allowed_models}
                # Recover both older whole-batch caches and individually validated
                # records, so one malformed record never discards three good ones.
                for model in allowed_models:
                    paths = [cache_dir / (keys[model] + ".json"), *(cache_dir / (_record_key(model, source_content[source_id]) + ".json") for source_id in source_map)]
                    for path in paths:
                        cached = _cache_read(path)
                        if not cached:
                            continue
                        try:
                            cached_usage = [UsageRecord.model_validate_json(json.dumps(item)) for item in cached["usage"]]
                            if any(record.success and (record.finish_reason == "length" or (record.finish_reason is None and record.output_tokens >= (record.max_completion_tokens or 3072))) for record in cached_usage):
                                raise ValueError("cached evidence may have been truncated")
                            cached_facts = [AtomicFact.model_validate_json(json.dumps(item)) for item in cached["facts"]]
                            for fact in cached_facts:
                                if fact.source_id not in source_map:
                                    raise ValueError("model crossed evidence ownership boundary")
                                raw = WireFact.model_validate({name: fact.model_dump(mode="json")[name] for name in WireFact.model_fields})
                                _normalize_fact(raw, source_map[fact.source_id], events_by_user.get(fact.user_id, ()))
                            for fact in cached_facts:
                                accepted_records.setdefault(fact.source_id, []).append(fact)
                            usage.extend(cached_usage)
                            cache_hits += 1
                        except (ValidationError, KeyError, ValueError) as exc:
                            telemetry.emit("evidence_rejected", stage="message_cache", model=model, **_rejection_details(exc))
                batch_usage_start = len(gateway.usage)
                for model in gateway.route_models(allowed_models, "message_extraction"):
                    pending_sources = {source_id: source for source_id, source in source_map.items() if source_id not in accepted_records}
                    if not pending_sources:
                        break
                    try:
                        response = gateway.complete(model=model, system=MESSAGE_SYSTEM, content=json.dumps([source_content[source_id] for source_id in pending_sources], sort_keys=True),
                                                    schema=MessageBatch.model_json_schema(), stage="message_extraction",
                                                    request_ids=tuple(request_by_user[source.user_id].request_id for source in pending_sources.values()), max_tokens=3072)
                        valid = _validate_records(response, pending_sources, events_by_user, telemetry, model)
                        for source_id, source_facts in valid.items():
                            accepted_records[source_id] = source_facts
                            _cache_write(cache_dir / (_record_key(model, source_content[source_id]) + ".json"), {
                                "facts": [fact.model_dump(mode="json") for fact in source_facts],
                                "usage": [record.model_dump(mode="json") for record in gateway.usage[batch_usage_start:]],
                            })
                    except (GroqError, ValidationError, ValueError, KeyError) as exc:
                        telemetry.emit("evidence_rejected", stage="message_batch", model=model, source_ids=list(pending_sources), **_rejection_details(exc))
                for source_id, message in source_map.items():
                    if source_id not in accepted_records:
                        model = text_model or gateway.capabilities["text_models"][-1]
                        try:
                            individual_start = len(gateway.usage)
                            response = gateway.complete(model=model, system=MESSAGE_SYSTEM, content=json.dumps([source_content[source_id]], sort_keys=True),
                                                        schema=MessageBatch.model_json_schema(), stage="message_individual",
                                                        request_ids=(request_by_user[message.user_id].request_id,), max_tokens=2048)
                            valid = _validate_records(response, {source_id: message}, events_by_user, telemetry, model, Decimal("0.65"))
                            if source_id not in valid:
                                raise ValueError("unresolved message")
                            accepted_records[source_id] = valid[source_id]
                            _cache_write(cache_dir / (_record_key(model, source_content[source_id]) + ".json"), {
                                "facts": [fact.model_dump(mode="json") for fact in valid[source_id]],
                                "usage": [record.model_dump(mode="json") for record in gateway.usage[individual_start:]],
                            })
                        except (GroqError, ValidationError, ValueError, KeyError) as exc:
                            telemetry.emit("evidence_rejected", stage="message_individual", model=model, source_ids=[source_id], **_rejection_details(exc))
                            warnings.append(f"unresolved_message:{source_id}")
                            accepted_records[source_id] = list(parse_message(message, events_by_user.get(message.user_id, ()), request_by_user[message.user_id]))
                    # A record may be present in both legacy and granular caches.
                    distinct = {fact.model_dump_json(): fact for fact in accepted_records[source_id]}
                    facts.extend(distinct.values())
        for link in images:
            if link.related_event_id is None:
                warnings.append(f"unresolved_image_link:{link.image_id}")
                continue
            event = event_by_id[link.related_event_id]
            path = (bundle.path / "media" / "images" / (link.image_id + ".png")).resolve()
            if not path.is_relative_to((bundle.path / "media" / "images").resolve()):
                raise ValueError("media path escapes dataset")
            sha, image_content = _image_content(path)
            if gateway is None:
                continue
            chosen: ResolvedEventAmount | None = None
            passes: list[DocumentEvidence] = []
            for pass_number in range(2):
                if pass_number:
                    _, image_content = _image_content(path, second_pass=True)
                system = VISION_SYSTEM if pass_number == 0 else VISION_SECOND_PASS
                allowed_vision = [vision_model] if vision_model else gateway.capabilities["vision_models"]
                image_context = {"event_type": str(event.event_type), "category": event.category, "direction": str(event.direction), "cash_state": str(event.status),
                           "currency": str(event.currency), "event_date": str(event.event_date), "settlement_date": str(event.settlement_date)}
                vision_max_tokens = 1536
                vision_parameters: dict[str, Any] = {"temperature": 0, "reasoning_effort": "none", "max_completion_tokens": vision_max_tokens}
                if pass_number:
                    vision_parameters["crop_strategy"] = "two_overlapping_crops_v2"
                vision_keys = {candidate_model: digest({"provider": "groq", "model": candidate_model, "parameters": vision_parameters, "prompt": digest(system),
                              "schema": digest(WireDocument.model_json_schema()), "image_sha256": sha, "context": image_context, "pass": pass_number}) for candidate_model in allowed_vision}
                cached_vision = {candidate_model for candidate_model in allowed_vision if (cache_dir / (vision_keys[candidate_model] + ".json")).exists()}
                model = gateway.route_models(allowed_vision, "vision_extraction" if pass_number == 0 else "vision_escalation", cached_vision)[0]
                key = vision_keys[model]
                cached = _cache_read(cache_dir / (key + ".json"))
                document: DocumentEvidence | None = None
                if cached:
                    try:
                        document = DocumentEvidence.model_validate_json(json.dumps(cached["document"]))
                        usage.extend(UsageRecord.model_validate_json(json.dumps(item)) for item in cached["usage"])
                        cache_hits += 1
                    except (ValidationError, ValueError, KeyError):
                        document = None
                if document is None:
                    try:
                        start_usage = len(gateway.usage)
                        response = gateway.complete(model=model, system=system,
                                                    content=[{"type": "text", "text": json.dumps(image_context)}, *image_content], schema=WireDocument.model_json_schema(),
                                                    stage="vision_extraction" if pass_number == 0 else "vision_escalation", max_tokens=vision_max_tokens,
                                                    request_ids=(request_by_user[link.user_id].request_id,), image_count=len(image_content))
                        document = _document(WireDocument.model_validate(response), link, sha, model, key)
                        _cache_write(cache_dir / (key + ".json"), {"document": document.model_dump(mode="json"),
                                                                "usage": [record.model_dump(mode="json") for record in gateway.usage[start_usage:]]})
                    except (GroqError, ValidationError, ValueError) as exc:
                        telemetry.emit("evidence_rejected", stage="vision_document", model=model, image_id=link.image_id, **_rejection_details(exc))
                        continue
                arithmetic_warnings = audit_document(document)
                if arithmetic_warnings:
                    document = document.model_copy(update={"warnings": tuple((*document.warnings, *arithmetic_warnings))})
                passes.append(document)
                candidate = resolve_document(document, event)
                if candidate:
                    if chosen and chosen.amount != candidate.amount:
                        warnings.append(f"document_disagreement:{link.image_id}")
                        # Do not turn disagreement into an invented consensus.
                        chosen = None
                    else:
                        chosen = candidate
                material_warnings = [warning for warning in document.warnings if warning != "ignored malformed numeric candidate"]
                uncertain = document.handwriting or document.cropped or bool(material_warnings) or chosen is None or chosen.confidence < Decimal("0.90")
                if not uncertain:
                    break
            if chosen is None and len(passes) > 1:
                try:
                    candidates = [{"document_index": index, "resolved": resolution.model_dump(mode="json") if resolution else None,
                                   "candidates": [candidate.model_dump(mode="json") for candidate in document.candidates],
                                   "arithmetic_verified": document.arithmetic_verified, "warnings": document.warnings}
                                  for index, document in enumerate(passes) for resolution in [resolve_document(document, event)]]
                    answer = gateway.complete(model=text_model or gateway.capabilities["text_models"][-1],
                                              system=ADJUDICATION_SYSTEM, content=json.dumps({"event": image_context, "documents": candidates}, default=str),
                                              schema=WireAdjudication.model_json_schema(), stage="vision_adjudication", max_tokens=512,
                                              request_ids=(request_by_user[link.user_id].request_id,))
                    adjudication = WireAdjudication.model_validate(answer)
                    index = adjudication.chosen_document_index
                    if index is not None and 0 <= index < len(passes) and _decimal(adjudication.confidence) >= Decimal("0.90"):
                        chosen = resolve_document(passes[index], event)
                except (GroqError, ValidationError, ValueError):
                    pass
            documents.extend(passes)
            if chosen is not None:
                resolutions.append(chosen)
            else:
                warnings.append(f"unresolved_image:{link.image_id}")
    finally:
        if gateway is not None:
            usage.extend(gateway.usage)
            if owns_gateway:
                gateway.close()
    resolved_amounts = {resolution.event_id: resolution.amount for resolution in resolutions}
    unresolved = tuple(event.event_id for event in bundle.events if event.user_id in request_by_user and event.amount is None and event.event_id not in resolved_amounts)
    unknown_users = tuple(sorted({event.user_id for event in bundle.events if event.event_id in unresolved and event.direction == "debit"
                                 and event.status in ("pending", "scheduled") and event.settlement_date and event.settlement_date >= request_by_user[event.user_id].request_date}))
    usage_by_id = {record.call_id: record for record in usage}
    fresh_ids = tuple(record.call_id for record in gateway.usage) if gateway else ()
    return EvidenceResult(facts=tuple(facts), resolved_amounts=resolved_amounts,
                          degraded=mode == "offline" or bool(unresolved) or set(modalities) != {"messages", "images"} or any(warning.startswith("unresolved_") for warning in warnings),
                          warnings=tuple(warnings), usage=tuple(usage_by_id.values()), documents=tuple(documents), resolutions=tuple(resolutions),
                          unresolved_event_ids=unresolved, unknown_liability_users=unknown_users,
                          capabilities=gateway.capabilities if gateway else {}, source_hashes=bundle.hashes,
                          prompt_version=PROMPT_VERSION, cache_hits=cache_hits, fresh_call_ids=fresh_ids,
                          reused_call_ids=tuple(call_id for call_id in usage_by_id if call_id not in set(fresh_ids)),
                          modalities=modalities, partial=set(modalities) != {"messages", "images"})
