"""Typed contracts shared by every agent in the pipeline.

These models are the interface between steps. `ingest` produces an `Invoice`;
`validate` turns one into a `ValidationReport`; `approve` turns that into an
`ApprovalOutcome`. Keeping the boundaries typed means a malformed handoff fails
loudly at the seam instead of silently three stages later.

`Invoice` doubles as the schema handed to the LLM for structured extraction, so
it deliberately avoids constructs the structured-output API can't express
(recursive types, numeric constraints, dict-valued fields).
"""

from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, Field


class SourceFormat(str, Enum):
    PDF = "pdf"
    TXT = "txt"
    JSON = "json"
    CSV = "csv"
    XML = "xml"
    UNKNOWN = "unknown"


class Severity(str, Enum):
    """How much a finding should influence the approval decision."""

    INFO = "info"
    WARNING = "warning"
    CRITICAL = "critical"


class Decision(str, Enum):
    APPROVE = "approve"
    REJECT = "reject"
    ESCALATE = "escalate"


class ExtractionMethod(str, Enum):
    """Which engine produced the invoice, for auditability."""

    STRUCTURED_PARSE = "structured_parse"  # JSON/XML/CSV read directly
    TEXT_PARSE = "text_parse"  # deterministic regex parser (offline path)
    LLM = "llm"  # model-driven extraction from unstructured text


# --------------------------------------------------------------------------
# Ingestion
# --------------------------------------------------------------------------


class LineItem(BaseModel):
    """A single billed line, transcribed exactly as the invoice printed it."""

    item: str = Field(description="Product name exactly as written on the invoice")
    quantity: int = Field(description="Units billed. Preserve negatives; do not clamp.")
    unit_price: float = Field(description="Price per unit in the invoice's currency")
    amount: float | None = Field(
        default=None, description="Line total if stated on the invoice, else null"
    )
    note: str | None = Field(
        default=None, description="Any qualifier such as 'rush order' or 'volume discount'"
    )


class Invoice(BaseModel):
    """Structured invoice. This is the schema the extraction LLM is asked to fill."""

    invoice_number: str = Field(description="Invoice identifier, e.g. INV-1001")
    vendor: str = Field(description="Billing vendor's company name")
    invoice_date: str | None = Field(
        default=None, description="Issue date normalized to YYYY-MM-DD, else null"
    )
    due_date: str | None = Field(
        default=None, description="Payment due date normalized to YYYY-MM-DD, else null"
    )
    line_items: list[LineItem] = Field(
        default_factory=list, description="Every billed line, including duplicates of the same item"
    )
    subtotal: float | None = Field(default=None, description="Pre-tax subtotal if stated")
    tax_amount: float | None = Field(default=None, description="Tax charged if stated")
    shipping: float | None = Field(default=None, description="Shipping/freight if stated")
    total: float | None = Field(default=None, description="Final amount payable")
    currency: str = Field(default="USD", description="ISO-4217 code, e.g. USD or EUR")
    payment_terms: str | None = Field(default=None, description="e.g. 'Net 30'")
    notes: str | None = Field(default=None, description="Free-text notes present on the invoice")
    revision: str | None = Field(default=None, description="Revision marker if the invoice is a restatement")


class ExtractionResult(BaseModel):
    """An `Invoice` plus the provenance needed to trust or distrust it."""

    invoice: Invoice
    method: ExtractionMethod
    source_format: SourceFormat
    confidence: float = 1.0
    # Problems the extractor noticed but could not fix (e.g. illegible total).
    extraction_notes: list[str] = Field(default_factory=list)
    # How many self-correction passes were spent before this result was accepted.
    attempts: int = 1


class ExtractionCritique(BaseModel):
    """The ingest step's self-review of its own extraction.

    Requested as structured output so the critique is machine-actionable rather
    than prose we'd have to re-parse.
    """

    is_faithful: bool = Field(
        description="True if every field is supported by the source document"
    )
    problems: list[str] = Field(
        default_factory=list, description="Specific, correctable discrepancies vs. the source"
    )
    suggested_fixes: list[str] = Field(
        default_factory=list, description="Concrete corrections to apply on the next attempt"
    )


# --------------------------------------------------------------------------
# Validation
# --------------------------------------------------------------------------


class Finding(BaseModel):
    """One validation observation. Codes are stable so they can be tested and counted."""

    code: str
    severity: Severity
    message: str
    field: str | None = None
    # Human-readable supporting detail, e.g. "requested 22, on hand 15".
    evidence: str | None = None


class ValidationReport(BaseModel):
    findings: list[Finding] = Field(default_factory=list)
    # Item name -> total quantity across all lines. Aggregated before stock checks
    # so an invoice cannot slip through by splitting one SKU across many lines.
    aggregated_quantities: dict[str, int] = Field(default_factory=dict)
    # Source item name -> resolved catalog name (or None when unmatched).
    resolved_items: dict[str, str | None] = Field(default_factory=dict)

    @property
    def critical(self) -> list[Finding]:
        return [f for f in self.findings if f.severity is Severity.CRITICAL]

    @property
    def warnings(self) -> list[Finding]:
        return [f for f in self.findings if f.severity is Severity.WARNING]

    @property
    def passed(self) -> bool:
        """No critical findings. Warnings still allow approval with scrutiny."""
        return not self.critical


# --------------------------------------------------------------------------
# Approval
# --------------------------------------------------------------------------


class ApprovalDecision(BaseModel):
    decision: Decision = Field(description="approve, reject, or escalate to a human")
    rationale: str = Field(description="Business reasoning a VP could read and act on")
    confidence: float = Field(default=0.5, description="0.0-1.0 confidence in this decision")
    policy_triggers: list[str] = Field(
        default_factory=list, description="Named policy rules that fired, e.g. OVER_SCRUTINY_THRESHOLD"
    )


class ApprovalOutcome(BaseModel):
    """The decision plus the audit trail of how it was reached.

    The critique loop can overturn the first decision; both are retained so the
    reasoning is reviewable rather than just the verdict.
    """

    final: ApprovalDecision
    initial: ApprovalDecision | None = None
    critique: str | None = None
    overturned: bool = False
    # True when a human controller made the final call at the review prompt.
    reviewed_by_human: bool = False
    # Deterministic rule outcomes, independent of the LLM's judgement.
    rule_triggers: list[str] = Field(default_factory=list)


# --------------------------------------------------------------------------
# Payment
# --------------------------------------------------------------------------


class PaymentResult(BaseModel):
    status: str  # success | skipped
    reference: str | None = None
    message: str = ""


# --------------------------------------------------------------------------
# Run
# --------------------------------------------------------------------------


class LLMUsage(BaseModel):
    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0

    def add(self, input_tokens: int, output_tokens: int) -> None:
        self.calls += 1
        self.input_tokens += input_tokens
        self.output_tokens += output_tokens


class RunResult(BaseModel):
    """Everything that happened to one invoice. Serialized into the HTML report."""

    source_path: str
    source_format: SourceFormat = SourceFormat.UNKNOWN
    extraction: ExtractionResult | None = None
    validation: ValidationReport | None = None
    approval: ApprovalOutcome | None = None
    payment: PaymentResult | None = None
    usage: LLMUsage = Field(default_factory=LLMUsage)
    error: str | None = None
    # Ordered, human-readable trace of what each agent did.
    trace: list[str] = Field(default_factory=list)

    @property
    def decision(self) -> Decision | None:
        return self.approval.final.decision if self.approval else None
