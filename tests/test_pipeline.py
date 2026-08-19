"""End-to-end runs through the compiled LangGraph pipeline."""

from __future__ import annotations

import pytest

from main import collect_invoices
from invoice_agents.support.config import Settings
from invoice_agents.workflow.pipeline import run_invoice, to_run_result
from invoice_agents.support.llm import LLMClient
from invoice_agents.support.models import (
    ApprovalDecision,
    Decision,
    ExtractionCritique,
    ExtractionMethod,
    Invoice,
    LineItem,
    LLMUsage,
)

# Decisions the offline pipeline must reach, judging each invoice against seed
# stock. Locking these down means a regression anywhere in the chain shows up as
# a changed verdict rather than a silently different number.
EXPECTED = {
    "invoice_1001.txt": Decision.APPROVE,
    "invoice_1002.txt": Decision.REJECT,
    "invoice_1003.txt": Decision.REJECT,
    "invoice_1004.json": Decision.APPROVE,
    "invoice_1004_revised.json": Decision.ESCALATE,
    "invoice_1005.json": Decision.REJECT,
    "invoice_1006.csv": Decision.APPROVE,
    "invoice_1007.csv": Decision.REJECT,
    "invoice_1008.txt": Decision.REJECT,
    "invoice_1009.json": Decision.REJECT,
    "invoice_1010.txt": Decision.APPROVE,
    "invoice_1011.pdf": Decision.APPROVE,
    "invoice_1012.pdf": Decision.APPROVE,
    "invoice_1013.pdf": Decision.REJECT,
    "invoice_1014.xml": Decision.ESCALATE,
    "invoice_1015.csv": Decision.APPROVE,
    "invoice_1016.json": Decision.REJECT,
}


@pytest.fixture
def batch(invoices, settings, db):
    """Process the whole sample set in order, sharing one ledger."""
    llm = LLMClient(offline=True)
    results = {}
    for path in collect_invoices(invoices, every_file=False):
        state, elapsed = run_invoice(path, settings, llm, db)
        results[path.name] = to_run_result(state, elapsed, LLMUsage())
    return results


class TestBatch:
    def test_every_invoice_reaches_a_decision(self, batch):
        assert len(batch) == 17
        assert all(result.decision is not None for result in batch.values())
        assert not [r for r in batch.values() if r.error]

    @pytest.mark.parametrize("name,expected", sorted(EXPECTED.items()))
    def test_decision(self, name, expected, batch):
        assert batch[name].decision is expected

    def test_only_approved_invoices_are_paid(self, batch):
        for result in batch.values():
            paid = result.payment.status == "success"
            assert paid == (result.decision is Decision.APPROVE)

    def test_approved_payments_carry_a_reference(self, batch):
        for result in batch.values():
            if result.decision is Decision.APPROVE:
                assert result.payment.reference.startswith("PAY-")

    def test_structured_formats_skip_the_model(self, batch):
        """JSON/XML/CSV are already structured; re-reading them buys nothing."""
        for name, result in batch.items():
            if name.endswith((".json", ".csv", ".xml")):
                assert result.extraction.method is ExtractionMethod.STRUCTURED_PARSE

    def test_every_stage_is_traced(self, batch):
        for result in batch.values():
            stages = [entry.split(":")[0] for entry in result.trace]
            assert stages[:1] == ["ingest"]
            assert {"validate", "approve", "pay"} <= set(stages)


class TestStockReservation:
    def test_reservation_makes_invoices_compete(self, invoices, db):
        """With reservations on, an earlier approval starves a later invoice."""
        settings = Settings(reserve_stock=True)
        llm = LLMClient(offline=True)

        first, _ = run_invoice(invoices / "invoice_1001.txt", settings, llm, db)  # takes 10 WidgetA
        assert first["approval"].final.decision is Decision.APPROVE

        second, _ = run_invoice(invoices / "invoice_1015.csv", settings, llm, db)  # wants 10 more
        codes = {finding.code for finding in second["validation"].findings}
        assert "STOCK_CONTENTION" in codes
        assert second["approval"].final.decision is Decision.REJECT

    def test_without_reservation_both_pass(self, invoices, db):
        settings = Settings(reserve_stock=False)
        llm = LLMClient(offline=True)
        run_invoice(invoices / "invoice_1001.txt", settings, llm, db)
        second, _ = run_invoice(invoices / "invoice_1015.csv", settings, llm, db)
        assert second["approval"].final.decision is Decision.APPROVE


class TestDuplicateDetection:
    def test_reprocessing_the_same_file_is_caught(self, invoices, settings, db):
        llm = LLMClient(offline=True)
        path = invoices / "invoice_1001.txt"
        run_invoice(path, settings, llm, db)
        second, _ = run_invoice(path, settings, llm, db)
        codes = {finding.code for finding in second["validation"].findings}
        assert "DUPLICATE_INVOICE" in codes
        assert second["approval"].final.decision is Decision.REJECT


class NeverSatisfiedLLM(LLMClient):
    """Critiques every extraction as faulty, to prove the retry loop terminates."""

    def available(self) -> bool:
        return True

    def with_tools(self, **kwargs):
        return "analysis", []

    def text(self, **kwargs) -> str:
        return "counter-argument"

    def structured(self, *, schema, **kwargs):
        if schema is Invoice:
            return Invoice(
                invoice_number="INV-1001",
                vendor="Widgets Inc.",
                invoice_date="2026-01-15",
                due_date="2026-02-01",
                line_items=[LineItem(item="WidgetA", quantity=10, unit_price=250.0)],
                total=5000.0,
            )
        if schema is ExtractionCritique:
            return ExtractionCritique(
                is_faithful=False, problems=["still wrong"], suggested_fixes=["try again"]
            )
        return ApprovalDecision(decision=Decision.APPROVE, rationale="fine")


class TestSelfCorrectionLoop:
    def test_retry_cycle_is_bounded(self, invoices, db):
        """An unsatisfiable critic must not spin the graph forever."""
        settings = Settings(max_extraction_retries=2)
        state, _ = run_invoice(invoices / "invoice_1001.txt", settings, NeverSatisfiedLLM(), db)

        assert state["extraction"].attempts == 3  # initial + 2 retries
        assert state["approval"] is not None  # the run still completed
        assert sum(1 for entry in state["trace"] if entry.startswith("ingest")) == 3

    def test_satisfied_critic_does_not_retry(self, invoices, settings, db):
        state, _ = run_invoice(invoices / "invoice_1001.txt", settings, LLMClient(offline=True), db)
        assert state["extraction"].attempts == 1


class TestHumanReview:
    """The --review prompt, driven by a stubbed controller.

    Escalation is the only decision the pipeline deliberately refuses to make
    alone, so it is the only place the prompt fires.
    """

    @staticmethod
    def _controller(verdict):
        """A stand-in controller that always answers the same way, and counts calls."""
        calls = []

        def review(invoice, validation, approval):
            calls.append(invoice.invoice_number)
            return verdict

        return review, calls

    def test_controller_can_release_an_escalated_invoice(self, invoices, settings, db):
        review, calls = self._controller(Decision.APPROVE)
        state, _ = run_invoice(
            invoices / "invoice_1014.xml", settings, LLMClient(offline=True), db, review
        )
        assert calls == ["INV-1014"]
        assert state["approval"].final.decision is Decision.APPROVE
        assert state["approval"].reviewed_by_human is True
        assert state["payment"].status == "success"

    def test_controller_can_reject_an_escalated_invoice(self, invoices, settings, db):
        review, _ = self._controller(Decision.REJECT)
        state, _ = run_invoice(
            invoices / "invoice_1014.xml", settings, LLMClient(offline=True), db, review
        )
        assert state["approval"].final.decision is Decision.REJECT
        assert state["payment"].status == "skipped"

    def test_declining_to_decide_leaves_it_held(self, invoices, settings, db):
        review, calls = self._controller(None)
        state, _ = run_invoice(
            invoices / "invoice_1014.xml", settings, LLMClient(offline=True), db, review
        )
        assert calls == ["INV-1014"]
        assert state["approval"].final.decision is Decision.ESCALATE
        assert state["approval"].reviewed_by_human is False

    @pytest.mark.parametrize("name", ["invoice_1001.txt", "invoice_1003.txt"])
    def test_settled_invoices_never_interrupt_a_human(self, name, invoices, settings, db):
        """Approve and reject are final; prompting on them would be pure friction."""
        review, calls = self._controller(Decision.APPROVE)
        run_invoice(invoices / name, settings, LLMClient(offline=True), db, review)
        assert calls == []

    def test_the_system_recommendation_survives_in_the_record(self, invoices, settings, db):
        review, _ = self._controller(Decision.APPROVE)
        state, _ = run_invoice(
            invoices / "invoice_1014.xml", settings, LLMClient(offline=True), db, review
        )
        rationale = state["approval"].final.rationale
        assert "Controller approved" in rationale
        assert "recommended escalate" in rationale
        assert "FX_BOOKING_REQUIRED" in rationale  # the original reasoning is retained
