"""Payment agent: settle approved invoices, record everything else.

Every outcome writes to the ledger, not just payments. An invoice that was
rejected still happened, and the ledger is what makes the next run able to spot a
vendor resubmitting an invoice that was already turned down.
"""

from __future__ import annotations

import logging
import uuid
from pathlib import Path

from ..support.config import DB_PATH, Settings
from ..support.models import ApprovalOutcome, Decision, Invoice, PaymentResult, ValidationReport
from ..support.db import record_invoice, reserve

logger = logging.getLogger(__name__)


def mock_payment(vendor: str, amount: float, currency: str = "USD") -> dict:
    """Stand-in for Acme's banking API. Returns a reference for reconciliation."""
    reference = f"PAY-{uuid.uuid4().hex[:10].upper()}"
    logger.info("Paid %s %.2f to %s (ref %s)", currency, amount, vendor, reference)
    return {"status": "success", "reference": reference}


def settle(
    invoice: Invoice,
    validation: ValidationReport,
    approval: ApprovalOutcome,
    settings: Settings,
    source_path: str,
    db_path: Path | str = DB_PATH,
) -> PaymentResult:
    """Pay, hold, or reject -- and record the outcome either way."""
    decision = approval.final.decision

    record_invoice(
        invoice_number=invoice.invoice_number or "(unnumbered)",
        vendor=invoice.vendor or None,
        total=invoice.total,
        revision=invoice.revision,
        decision=decision.value,
        source_path=source_path,
        db_path=db_path,
    )

    if decision is Decision.APPROVE:
        response = mock_payment(invoice.vendor, invoice.total or 0.0, invoice.currency)

        if settings.reserve_stock:
            # Commit the stock only now. Reserving at validation time would let a
            # rejected invoice hold inventory hostage from a legitimate one.
            allocations = {
                item: qty for item, qty in validation.aggregated_quantities.items() if qty > 0
            }
            reserve(invoice.invoice_number or "(unnumbered)", allocations, db_path)

        return PaymentResult(
            status="success",
            reference=response["reference"],
            message=f"Paid {invoice.currency} {invoice.total:,.2f} to {invoice.vendor}",
        )

    # The message stays short on purpose: the rationale and the findings are
    # rendered next to it, and repeating them here made the output unreadable.
    blockers = ", ".join(sorted({f.code for f in validation.critical})[:3]) if validation.critical else ""

    if decision is Decision.ESCALATE:
        logger.info("Held %s for human review", invoice.invoice_number)
        return PaymentResult(status="skipped", message="Held for controller review, no payment issued")

    logger.info("Rejected %s (%s)", invoice.invoice_number, blockers or "policy")
    return PaymentResult(
        status="skipped",
        message=f"No payment issued ({blockers})" if blockers else "No payment issued",
    )
