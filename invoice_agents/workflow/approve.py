"""Approval agent: the VP-level decision, with a rule floor and a critique loop.

Three passes, in this order:

1. **Rules.** Deterministic policy produces a baseline decision from the
   validation findings and the invoice total. This runs always, including
   offline, and it is the floor.
2. **Reasoning.** The model investigates using real tools against inventory,
   the vendor master, and the ledger, then commits to a decision with reasoning.
3. **Critique.** The model is asked to argue the opposite case and re-decide.
   Self-consistency is not evidence, so the first answer has to survive an
   adversarial pass before it counts.

The floor is the important part. The model may make a decision *more*
conservative -- approve to escalate, escalate to reject -- but it can never
overturn a deterministic rejection. An invoice billing 22 units of a product with
15 in stock does not become payable because a language model found the vendor
persuasive.
"""

from __future__ import annotations

import json
from pathlib import Path

from ..support.config import DB_PATH, Settings
from ..support.llm import LLMClient, LLMUnavailable
from ..support.models import (
    ApprovalDecision,
    ApprovalOutcome,
    Decision,
    Invoice,
    Severity,
    ValidationReport,
)
from ..support.tools import ANTHROPIC_TOOLS, dispatch

# Higher is more conservative. Used to take the strictest of several opinions.
_CAUTION = {Decision.APPROVE: 0, Decision.ESCALATE: 1, Decision.REJECT: 2}

SYSTEM = """You are the VP of Finance at Acme Corp, a PE-backed manufacturer, reviewing supplier invoices for payment.

Acme loses $2M a year to manual invoice handling, so most invoices must clear without you. Your job is to catch the ones that must not.

Decide one of:
- approve: pay it now
- escalate: hold for a human controller, stating precisely what they must confirm
- reject: do not pay, with the reason recorded for the vendor

Principles:
- A validation finding marked CRITICAL is disqualifying. Do not approve around it.
- Urgency is not evidence. Invoices demanding immediate payment or an unusual payment channel get more scrutiny, never less.
- Rejecting a legitimate invoice costs a supplier relationship. Paying a fraudulent one costs cash that never comes back. When genuinely uncertain, escalate rather than guessing.
- Use the tools to verify claims before you rely on them. Do not assume stock levels or vendor status.
- Write for a controller who will act on your words, not for a model. Be specific and brief."""


def decide(
    invoice: Invoice,
    validation: ValidationReport,
    settings: Settings,
    llm: LLMClient,
    db_path: Path | str = DB_PATH,
) -> ApprovalOutcome:
    """Produce an approval decision with its full reasoning trail."""
    rule_decision, triggers = apply_rules(invoice, validation, settings)

    if not llm.available():
        return ApprovalOutcome(
            final=ApprovalDecision(
                decision=rule_decision,
                rationale=_rule_rationale(rule_decision, triggers, validation),
                confidence=0.9 if triggers else 0.7,
                policy_triggers=triggers,
            ),
            rule_triggers=triggers,
        )

    try:
        initial, tool_log = _reason(invoice, validation, rule_decision, triggers, llm, db_path)
        critique_text, revised = _critique(invoice, validation, initial, rule_decision, triggers, llm)
    except LLMUnavailable as exc:
        # A model outage must not stop payments; fall back to the rule floor.
        return ApprovalOutcome(
            final=ApprovalDecision(
                decision=rule_decision,
                rationale=f"{_rule_rationale(rule_decision, triggers, validation)} (model unavailable: {exc})",
                confidence=0.6,
                policy_triggers=triggers,
            ),
            rule_triggers=triggers,
        )

    # A model may always be MORE cautious than the rules, but only for a reason.
    # On an invoice with nothing flagged and no threshold crossed, "something might
    # be wrong" is not a reason: honouring it holds every clean invoice for a human
    # and deletes the entire benefit of automating. Asking a model to argue the
    # opposite case reliably produces an argument, so the guard is in code.
    if not (validation.critical or validation.warnings) and not triggers:
        initial = _hold_to(initial, rule_decision)
        revised = _hold_to(revised, rule_decision)

    # The strictest of: policy floor, first opinion, post-critique opinion.
    final = max(
        (revised, initial, ApprovalDecision(
            decision=rule_decision, rationale="Policy floor", policy_triggers=triggers
        )),
        key=lambda d: _CAUTION[d.decision],
    )
    if final is not revised:
        final = ApprovalDecision(
            decision=final.decision,
            rationale=(
                f"{revised.rationale}\n\nPolicy floor applied: {', '.join(triggers) or 'critical findings'} "
                f"requires {final.decision.value}, which supersedes the model's {revised.decision.value}."
            ),
            confidence=max(final.confidence, revised.confidence),
            policy_triggers=sorted(set(triggers) | set(revised.policy_triggers)),
        )

    if tool_log:
        final.rationale += "\n\nEvidence gathered: " + "; ".join(tool_log[:6])

    return ApprovalOutcome(
        final=final,
        initial=initial,
        critique=critique_text,
        overturned=initial.decision != final.decision,
        rule_triggers=triggers,
    )


# --------------------------------------------------------------------------
# Deterministic policy
# --------------------------------------------------------------------------


def apply_rules(invoice: Invoice, validation: ValidationReport, settings: Settings) -> tuple[Decision, list[str]]:
    """Acme's written approval policy, as code. No model involved."""
    policy = settings.policy
    triggers: list[str] = []
    decision = Decision.APPROVE

    def escalate_to(target: Decision, trigger: str) -> None:
        nonlocal decision
        triggers.append(trigger)
        if _CAUTION[target] > _CAUTION[decision]:
            decision = target

    if validation.critical:
        codes = sorted({finding.code for finding in validation.critical})
        escalate_to(Decision.REJECT, f"CRITICAL_FINDINGS[{','.join(codes)}]")

    total = invoice.total or 0.0
    if total >= policy.hard_ceiling:
        escalate_to(Decision.REJECT, f"OVER_HARD_CEILING[{policy.hard_ceiling:,.0f}]")
    elif total >= policy.scrutiny_threshold:
        escalate_to(Decision.ESCALATE, f"OVER_SCRUTINY_THRESHOLD[{policy.scrutiny_threshold:,.0f}]")

    codes = {finding.code for finding in validation.findings}
    if "REVISION_OF_PRIOR" in codes:
        escalate_to(Decision.ESCALATE, "REVISION_REQUIRES_CONFIRMATION")
    if "NON_SETTLEABLE_CURRENCY" in codes:
        escalate_to(Decision.ESCALATE, "FX_BOOKING_REQUIRED")
    if "VENDOR_RENAMED" in codes:
        triggers.append("VENDOR_MASTER_UPDATE_NEEDED")
    if "PRESSURE_LANGUAGE" in codes:
        triggers.append("PRESSURE_LANGUAGE_PRESENT")

    return decision, triggers


def _hold_to(decision: ApprovalDecision, ceiling: Decision) -> ApprovalDecision:
    """Cap a decision at `ceiling`, keeping the model's reasoning on the record."""
    if _CAUTION[decision.decision] <= _CAUTION[ceiling]:
        return decision
    return decision.model_copy(
        update={
            "decision": ceiling,
            "rationale": (
                f"{decision.rationale}\n\n[Capped at {ceiling.value}: the model proposed "
                f"{decision.decision.value}, but no validation finding and no policy trigger "
                f"supports going further on an invoice where every check passed.]"
            ),
        }
    )


def _rule_rationale(decision: Decision, triggers: list[str], validation: ValidationReport) -> str:
    """Readable explanation for the deterministic path (offline or model outage)."""
    if decision is Decision.APPROVE:
        warnings = len(validation.warnings)
        suffix = f" {warnings} warning(s) noted but none block payment." if warnings else ""
        return f"All validation checks passed and the total is within delegated authority.{suffix}"

    verb = "Rejected" if decision is Decision.REJECT else "Held for a controller"
    parts = [f"{verb} under Acme approval policy."]

    if validation.critical:
        codes = sorted({finding.code for finding in validation.critical})
        parts.append(f"{len(validation.critical)} critical finding(s) block payment: {', '.join(codes)}.")
    if triggers:
        parts.append(f"Policy triggers: {', '.join(triggers)}.")
    return " ".join(parts)


# --------------------------------------------------------------------------
# Model passes
# --------------------------------------------------------------------------


def _findings_block(validation: ValidationReport) -> str:
    if not validation.findings:
        return "No findings. Every check passed."
    order = {Severity.CRITICAL: 0, Severity.WARNING: 1, Severity.INFO: 2}
    lines = []
    for finding in sorted(validation.findings, key=lambda f: order[f.severity]):
        evidence = f" | {finding.evidence}" if finding.evidence else ""
        lines.append(f"- [{finding.severity.value.upper()}] {finding.code}: {finding.message}{evidence}")
    return "\n".join(lines)


def _invoice_block(invoice: Invoice, validation: ValidationReport) -> str:
    items = "\n".join(
        f"  - {line.item} x{line.quantity} @ {line.unit_price:,.2f}"
        + (f" ({line.note})" if line.note else "")
        for line in invoice.line_items
    ) or "  (none)"
    aggregated = ", ".join(f"{k}={v}" for k, v in validation.aggregated_quantities.items()) or "none"
    return f"""Invoice {invoice.invoice_number or '(no number)'}
Vendor: {invoice.vendor or '(none)'}
Issued: {invoice.invoice_date or 'unknown'}   Due: {invoice.due_date or 'unknown'}   Terms: {invoice.payment_terms or 'unstated'}
Total: {invoice.total if invoice.total is not None else 'unknown'} {invoice.currency}
Line items:
{items}
Quantities aggregated per product: {aggregated}
Notes on invoice: {invoice.notes or '(none)'}"""


def _reason(invoice, validation, rule_decision, triggers, llm, db_path):
    """Pass 2: investigate with tools, then commit to a structured decision."""
    prompt = f"""Review this invoice for payment.

{_invoice_block(invoice, validation)}

Automated validation findings:
{_findings_block(validation)}

Acme policy engine baseline: {rule_decision.value.upper()} (triggers: {', '.join(triggers) or 'none'})

Verify anything you intend to rely on using the tools, then state your decision and reasoning."""

    analysis, tool_log = llm.with_tools(
        system=SYSTEM,
        prompt=prompt,
        tools=ANTHROPIC_TOOLS,
        dispatch_fn=lambda name, args: dispatch(name, args, db_path),
    )

    decision = llm.structured(
        system=SYSTEM,
        prompt=f"""{prompt}

Your analysis:
{analysis}

Record your decision.""",
        schema=ApprovalDecision,
    )
    return decision, tool_log


def _critique(invoice, validation, initial, rule_decision, triggers, llm):
    """Pass 3: argue the opposite case, then re-decide in light of it."""
    opposite = "rejecting" if initial.decision is Decision.APPROVE else "approving"

    critique = llm.text(
        system=SYSTEM,
        prompt=f"""You decided to {initial.decision.value} invoice {invoice.invoice_number}:

{initial.rationale}

Now argue the strongest possible case for {opposite} it instead. Attack your own reasoning: what evidence did you weight too heavily, what did you fail to check, what would an auditor say you missed? Be concrete and do not defend your original decision.

Invoice under review:
{_invoice_block(invoice, validation)}

Findings:
{_findings_block(validation)}""",
        max_tokens=1200,
    )

    revised = llm.structured(
        system=SYSTEM,
        prompt=f"""Invoice {invoice.invoice_number}.

{_invoice_block(invoice, validation)}

Findings:
{_findings_block(validation)}

Policy engine baseline: {rule_decision.value.upper()} (triggers: {', '.join(triggers) or 'none'})

Your initial decision was {initial.decision.value.upper()}: {initial.rationale}

The counter-argument against it:
{critique}

Weigh both and record your final decision.

Change your decision only if the counter-argument identifies something specific and checkable: a named validation finding, a number that does not add up, a fact in the document. "An automated system might have missed something", "the quantities should be verified", and similar generic caution are not reasons -- every invoice could attract them, and holding every invoice for a human is the exact cost this system exists to remove. If the counter-argument produced nothing concrete, restate your original decision and say so.""",
        schema=ApprovalDecision,
    )
    return critique, revised
