"""Approval policy, and the safety property that the model cannot override it."""

from __future__ import annotations

import pytest

from invoice_agents.workflow.approve import apply_rules, decide
from invoice_agents.workflow.validate import validate
from invoice_agents.support.llm import LLMClient, LLMUnavailable
from invoice_agents.support.models import (
    ApprovalDecision,
    Decision,
    Finding,
    Invoice,
    LineItem,
    Severity,
    ValidationReport,
)


class ScriptedLLM(LLMClient):
    """A model that returns whatever the test tells it to.

    Real credentials are never needed to test the reconciliation logic, which is
    where the safety guarantee actually lives.
    """

    def __init__(self, decisions: list[Decision]) -> None:
        super().__init__(offline=False)
        self._decisions = list(decisions)
        self.calls: list[str] = []

    def available(self) -> bool:
        return True

    def with_tools(self, **kwargs):
        self.calls.append("with_tools")
        return "analysis", ['check_stock({"item": "WidgetA"}) -> {"sufficient": true}']

    def text(self, **kwargs) -> str:
        self.calls.append("text")
        return "The counter-argument."

    def structured(self, *, schema, **kwargs):
        self.calls.append("structured")
        return ApprovalDecision(
            decision=self._decisions.pop(0), rationale="Model rationale.", confidence=0.8
        )


class BrokenLLM(LLMClient):
    """A model that is configured but unreachable."""

    def available(self) -> bool:
        return True

    def with_tools(self, **kwargs):
        raise LLMUnavailable("upstream outage")


def clean_invoice(total: float = 5000.0, **overrides) -> Invoice:
    base = dict(
        invoice_number="INV-9001",
        vendor="Widgets Inc.",
        invoice_date="2026-01-15",
        due_date="2026-02-14",
        line_items=[LineItem(item="WidgetA", quantity=4, unit_price=250.0)],
        total=total,
        currency="USD",
        payment_terms="Net 30",
    )
    base.update(overrides)
    return Invoice(**base)


def report_with(*findings: Finding) -> ValidationReport:
    return ValidationReport(findings=list(findings))


CRITICAL = Finding(code="INSUFFICIENT_STOCK", severity=Severity.CRITICAL, message="not enough stock")
WARNING = Finding(code="VENDOR_RENAMED", severity=Severity.WARNING, message="vendor rebranded")


class TestRules:
    def test_clean_invoice_under_threshold_approves(self, settings):
        decision, triggers = apply_rules(clean_invoice(), ValidationReport(), settings)
        assert decision is Decision.APPROVE
        assert triggers == []

    def test_any_critical_finding_rejects(self, settings):
        decision, triggers = apply_rules(clean_invoice(), report_with(CRITICAL), settings)
        assert decision is Decision.REJECT
        assert any("CRITICAL_FINDINGS" in t for t in triggers)

    def test_above_scrutiny_threshold_escalates(self, settings):
        decision, triggers = apply_rules(clean_invoice(total=15_000), ValidationReport(), settings)
        assert decision is Decision.ESCALATE
        assert any("OVER_SCRUTINY_THRESHOLD" in t for t in triggers)

    def test_above_hard_ceiling_rejects(self, settings):
        decision, _ = apply_rules(clean_invoice(total=60_000), ValidationReport(), settings)
        assert decision is Decision.REJECT

    def test_just_under_the_threshold_still_approves(self, settings):
        """INV-1012 sits $25 below the line by design; the boundary must not drift."""
        decision, _ = apply_rules(clean_invoice(total=9_975), ValidationReport(), settings)
        assert decision is Decision.APPROVE

    @pytest.mark.parametrize(
        "code", ["REVISION_OF_PRIOR", "NON_SETTLEABLE_CURRENCY"]
    )
    def test_conditions_needing_a_human_escalate(self, code, settings):
        finding = Finding(code=code, severity=Severity.WARNING, message="needs a person")
        decision, _ = apply_rules(clean_invoice(), report_with(finding), settings)
        assert decision is Decision.ESCALATE


class TestModelCannotOverrideThePolicyFloor:
    """The central safety property of the system."""

    def test_model_approval_cannot_rescue_a_rejected_invoice(self, settings, db):
        outcome = decide(
            clean_invoice(), report_with(CRITICAL), settings,
            ScriptedLLM([Decision.APPROVE, Decision.APPROVE]), db,
        )
        assert outcome.final.decision is Decision.REJECT
        assert "Policy floor applied" in outcome.final.rationale

    def test_model_may_be_more_conservative_when_a_finding_supports_it(self, settings, db):
        """A warning is something to point at, so going further is legitimate."""
        outcome = decide(
            clean_invoice(), report_with(WARNING), settings,
            ScriptedLLM([Decision.REJECT, Decision.REJECT]), db,
        )
        assert outcome.final.decision is Decision.REJECT

    def test_model_agreement_approves(self, settings, db):
        outcome = decide(
            clean_invoice(), ValidationReport(), settings,
            ScriptedLLM([Decision.APPROVE, Decision.APPROVE]), db,
        )
        assert outcome.final.decision is Decision.APPROVE

    def test_critique_can_overturn_an_approval(self, settings, db):
        outcome = decide(
            clean_invoice(), report_with(WARNING), settings,
            ScriptedLLM([Decision.APPROVE, Decision.REJECT]), db,
        )
        assert outcome.final.decision is Decision.REJECT
        assert outcome.overturned is True
        assert outcome.critique

    def test_critique_cannot_relax_an_initial_rejection(self, settings, db):
        """The ratchet is deliberately one-way: a false approve costs cash."""
        outcome = decide(
            clean_invoice(), report_with(WARNING), settings,
            ScriptedLLM([Decision.REJECT, Decision.APPROVE]), db,
        )
        assert outcome.final.decision is Decision.REJECT

    def test_the_critique_pass_actually_runs(self, settings, db):
        llm = ScriptedLLM([Decision.APPROVE, Decision.APPROVE])
        decide(clean_invoice(), ValidationReport(), settings, llm, db)
        assert llm.calls == ["with_tools", "structured", "text", "structured"]

    def test_tool_evidence_is_recorded_on_the_decision(self, settings, db):
        outcome = decide(
            clean_invoice(), ValidationReport(), settings,
            ScriptedLLM([Decision.APPROVE, Decision.APPROVE]), db,
        )
        assert "Evidence gathered" in outcome.final.rationale


class TestBaselessEscalationIsCapped:
    """Guards the straight-through rate against a hedging model.

    Found by running the pipeline on a local 7B: the critique pass escalated five
    clean invoices on reasoning like "an automated system might miss something",
    taking straight-through processing to zero. Asking a model to argue the
    opposite case reliably produces an argument, so the limit lives in code.
    """

    @pytest.mark.parametrize("verdict", [Decision.ESCALATE, Decision.REJECT])
    def test_a_clean_invoice_cannot_be_escalated_on_a_hunch(self, verdict, settings, db):
        outcome = decide(
            clean_invoice(), ValidationReport(), settings,
            ScriptedLLM([verdict, verdict]), db,
        )
        assert outcome.final.decision is Decision.APPROVE

    def test_the_capped_reasoning_stays_on_the_record(self, settings, db):
        """Suppressing the decision must not suppress the argument."""
        outcome = decide(
            clean_invoice(), ValidationReport(), settings,
            ScriptedLLM([Decision.ESCALATE, Decision.ESCALATE]), db,
        )
        assert "Capped at approve" in outcome.final.rationale
        assert "Model rationale." in outcome.final.rationale

    def test_a_policy_trigger_alone_justifies_escalating(self, settings, db):
        """No findings, but over the scrutiny threshold: the model may go further."""
        outcome = decide(
            clean_invoice(total=15_000), ValidationReport(), settings,
            ScriptedLLM([Decision.REJECT, Decision.REJECT]), db,
        )
        assert outcome.final.decision is Decision.REJECT


class TestDegradation:
    def test_model_outage_falls_back_to_the_rules(self, settings, db):
        outcome = decide(clean_invoice(), report_with(CRITICAL), settings, BrokenLLM(), db)
        assert outcome.final.decision is Decision.REJECT
        assert "model unavailable" in outcome.final.rationale

    def test_offline_mode_uses_the_rules_and_calls_nothing(self, settings, db):
        outcome = decide(clean_invoice(), ValidationReport(), settings, LLMClient(offline=True), db)
        assert outcome.final.decision is Decision.APPROVE
        assert outcome.critique is None

    def test_offline_rationale_names_the_blocking_codes(self, settings, db, load):
        invoice, document = load("invoice_1013.json")
        validation = validate(invoice, settings, db, source_text=document.text)
        outcome = decide(invoice, validation, settings, LLMClient(offline=True), db)
        assert "TOTAL_MISMATCH" in outcome.final.rationale
        assert "INSUFFICIENT_STOCK" in outcome.final.rationale
