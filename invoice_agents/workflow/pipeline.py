"""LangGraph orchestration for the invoice pipeline.

    ingest -> critique -> [retry?] -> validate -> approve -> review -> pay

The edge from `critique` back to `ingest` is the self-correction loop, expressed
as an actual cycle in the graph rather than a `for` loop hidden inside a
function. That is most of why LangGraph is here: the retry is visible in the
topology, bounded by `max_extraction_retries`, and every intermediate state is
checkpointed, so a run can be replayed to see how a decision was reached.

State holds only JSON-serializable values and Pydantic models so the checkpointer
can persist it.
"""

from __future__ import annotations

import operator
import time
from pathlib import Path
from typing import Annotated, Any, Callable, TypedDict

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from ..support.config import DB_PATH, Settings
from ..support.llm import LLMClient
from ..support.models import (
    ApprovalOutcome,
    Decision,
    ExtractionCritique,
    ExtractionResult,
    LLMUsage,
    PaymentResult,
    RunResult,
    SourceFormat,
    ValidationReport,
)
from ..support.readers import RawDocument, read_source
from . import approve as approve_step
from . import ingest as ingest_step
from . import pay as pay_step
from . import validate as validate_step


class PipelineState(TypedDict, total=False):
    """Shared state. `trace` accumulates across nodes; everything else is replaced."""

    source_path: str
    source_format: str
    source_text: str
    structured: dict[str, Any] | None
    read_notes: list[str]

    extraction: ExtractionResult | None
    critique: ExtractionCritique | None
    feedback: list[str]
    attempts: int

    validation: ValidationReport | None
    approval: ApprovalOutcome | None
    payment: PaymentResult | None

    trace: Annotated[list[str], operator.add]
    error: str | None


def _document(state: PipelineState) -> RawDocument:
    """Rebuild the reader's view from serializable state."""
    return RawDocument(
        path=Path(state["source_path"]),
        source_format=SourceFormat(state.get("source_format", "unknown")),
        text=state.get("source_text", ""),
        structured=state.get("structured"),
        read_notes=list(state.get("read_notes", [])),
    )


# Called with (invoice, validation, approval); returns the controller's decision,
# or None to leave the invoice on hold. Supplied by the caller so the workflow
# never has to know whether it is talking to a terminal.
ReviewFn = Callable[[object, object, ApprovalOutcome], Decision | None]

_REVIEW_VERB = {Decision.APPROVE: "approved", Decision.REJECT: "rejected"}


def build_graph(
    settings: Settings,
    llm: LLMClient,
    db_path: Path | str = DB_PATH,
    review_fn: ReviewFn | None = None,
):
    """Compile the pipeline. `settings`, `llm`, and `db_path` are closed over."""

    def ingest(state: PipelineState) -> dict:
        attempt = state.get("attempts", 0) + 1
        feedback = state.get("feedback") or []
        result = ingest_step.extract(_document(state), settings, llm, feedback, attempt)

        detail = f"{len(result.invoice.line_items)} line item(s) via {result.method.value}"
        retry = f" (retry {attempt - 1})" if attempt > 1 else ""
        return {
            "extraction": result,
            "attempts": attempt,
            "trace": [f"ingest{retry}: {detail}"],
        }

    def critique(state: PipelineState) -> dict:
        extraction = state["extraction"]
        result = ingest_step.critique(_document(state), extraction, llm)

        if result.is_faithful:
            return {"critique": result, "feedback": [], "trace": ["critique: extraction is faithful to the source"]}

        problems = result.problems or ["unspecified discrepancy"]
        return {
            "critique": result,
            # Fixes are more actionable than the problem statements; fall back to
            # the problems when the model didn't propose a correction.
            "feedback": result.suggested_fixes or problems,
            "trace": [f"critique: {len(problems)} problem(s) found - {'; '.join(problems[:3])}"],
        }

    def should_retry(state: PipelineState) -> str:
        """Cycle back to extraction while the critique still objects."""
        critique_result = state.get("critique")
        if critique_result is None or critique_result.is_faithful:
            return "validate"
        if state.get("attempts", 1) > settings.max_extraction_retries:
            return "validate"  # bounded: accept the best effort and let validation judge it
        return "ingest"

    def validate(state: PipelineState) -> dict:
        extraction = state["extraction"]
        report = validate_step.validate(
            extraction.invoice, settings, db_path, source_text=state.get("source_text")
        )
        summary = (
            f"{len(report.critical)} critical, {len(report.warnings)} warning(s)"
            if report.findings
            else "no findings"
        )
        return {"validation": report, "trace": [f"validate: {summary}"]}

    def approve(state: PipelineState) -> dict:
        outcome = approve_step.decide(
            state["extraction"].invoice, state["validation"], settings, llm, db_path
        )
        note = " (overturned by critique)" if outcome.overturned else ""
        return {"approval": outcome, "trace": [f"approve: {outcome.final.decision.value}{note}"]}

    def review(state: PipelineState) -> dict:
        """Hand an escalated invoice to a person, if one is available.

        Escalation already means "a human must decide this", so this is the only
        point where a prompt is warranted. Approvals and rejections pass straight
        through -- interrupting those would be friction with no decision behind it.
        """
        outcome = state["approval"]
        if review_fn is None or outcome.final.decision is not Decision.ESCALATE:
            return {}

        verdict = review_fn(state["extraction"].invoice, state["validation"], outcome)
        if verdict is None:
            return {"trace": ["review: controller left it on hold"]}

        decided = outcome.model_copy(deep=True)
        decided.final = decided.final.model_copy(
            update={
                "decision": verdict,
                "rationale": (
                    f"Controller {_REVIEW_VERB[verdict]} this at review; the system had "
                    f"recommended {outcome.final.decision.value}.\n\n{outcome.final.rationale}"
                ),
            }
        )
        decided.reviewed_by_human = True
        return {
            "approval": decided,
            "trace": [f"review: controller {_REVIEW_VERB[verdict]} it"],
        }

    def pay(state: PipelineState) -> dict:
        result = pay_step.settle(
            state["extraction"].invoice,
            state["validation"],
            state["approval"],
            settings,
            state["source_path"],
            db_path,
        )
        return {"payment": result, "trace": [f"pay: {result.status} - {result.message}"]}

    graph = StateGraph(PipelineState)
    graph.add_node("ingest", ingest)
    graph.add_node("critique", critique)
    graph.add_node("validate", validate)
    graph.add_node("approve", approve)
    graph.add_node("review", review)
    graph.add_node("pay", pay)

    graph.add_edge(START, "ingest")
    graph.add_edge("ingest", "critique")
    graph.add_conditional_edges("critique", should_retry, {"ingest": "ingest", "validate": "validate"})
    graph.add_edge("validate", "approve")
    graph.add_edge("approve", "review")
    graph.add_edge("review", "pay")
    graph.add_edge("pay", END)

    return graph.compile(checkpointer=MemorySaver())


def initial_state(path: Path | str) -> PipelineState:
    """Read a file and seed the pipeline state from it."""
    document = read_source(path)
    return {
        "source_path": str(path),
        "source_format": document.source_format.value,
        "source_text": document.text,
        "structured": document.structured,
        "read_notes": document.read_notes,
        "attempts": 0,
        "feedback": [],
        "trace": [],
    }


def run_invoice(
    path: Path | str,
    settings: Settings,
    llm: LLMClient,
    db_path: Path | str = DB_PATH,
    review_fn: ReviewFn | None = None,
):
    """Run one invoice end to end. Returns the final state and elapsed seconds."""
    app = build_graph(settings, llm, db_path, review_fn)
    started = time.perf_counter()
    final = app.invoke(
        initial_state(path),
        config={"configurable": {"thread_id": str(path)}, "recursion_limit": 50},
    )
    return final, time.perf_counter() - started


def to_run_result(state: PipelineState, elapsed: float, usage: LLMUsage) -> RunResult:
    """Flatten the final graph state into the serializable record the reports read."""
    return RunResult(
        source_path=state.get("source_path", ""),
        source_format=SourceFormat(state.get("source_format", "unknown")),
        extraction=state.get("extraction"),
        validation=state.get("validation"),
        approval=state.get("approval"),
        payment=state.get("payment"),
        usage=usage,
        error=state.get("error"),
        trace=list(state.get("trace", [])),
    )
