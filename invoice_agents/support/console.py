"""Live terminal output.

The audience is an AP controller, not a developer. Every invoice shows the four
stages it passed through, what each one concluded, and -- when the answer is no
-- exactly which check said no. The batch summary closes on the number that
justifies the project: how many invoices never needed a human.
"""

from __future__ import annotations

import sys
from pathlib import Path

from rich.console import Console, Group
from rich.panel import Panel
from rich.prompt import Prompt
from rich.rule import Rule
from rich.table import Table
from rich.text import Text

from .config import Settings
from .llm import LLMClient
from .models import Decision, RunResult, Severity

DECISION_STYLE = {
    Decision.APPROVE: ("green", "APPROVED"),
    Decision.ESCALATE: ("yellow", "HELD FOR REVIEW"),
    Decision.REJECT: ("red", "REJECTED"),
}

SEVERITY_STYLE = {
    Severity.CRITICAL: "bold red",
    Severity.WARNING: "yellow",
    Severity.INFO: "dim",
}


class ConsoleReporter:
    def __init__(self, console: Console | None = None, quiet: bool = False) -> None:
        self.console = console or Console()
        self.quiet = quiet

    # -- run header --------------------------------------------------------

    def header(self, settings: Settings, llm: LLMClient, db_path: Path, count: int) -> None:
        if self.quiet:
            return
        table = Table.grid(padding=(0, 2))
        table.add_column(style="dim")
        table.add_column()
        table.add_row("Reasoning engine", llm.describe())
        table.add_row("Inventory database", str(db_path))
        table.add_row("Scrutiny threshold", f"${settings.policy.scrutiny_threshold:,.0f}")
        table.add_row("Hard ceiling", f"${settings.policy.hard_ceiling:,.0f}")
        table.add_row("Reference date", settings.reference_date)
        table.add_row("Stock reservation", "on (cross-invoice)" if settings.reserve_stock else "off (per-invoice)")
        table.add_row("Invoices queued", str(count))

        self.console.print()
        self.console.print(Panel(table, title="[bold]Acme Corp · Invoice Processing[/bold]", border_style="blue"))

    # -- per invoice -------------------------------------------------------

    def invoice_result(self, result: RunResult) -> None:
        if self.quiet:
            return

        name = Path(result.source_path).name

        if result.error:
            self.console.print(
                Panel(Text(result.error, style="red"), title=f"[red]{name} · FAILED[/red]", border_style="red")
            )
            return

        invoice = result.extraction.invoice if result.extraction else None
        decision = result.decision
        style, label = DECISION_STYLE.get(decision, ("white", "UNKNOWN"))

        heading = Table.grid(padding=(0, 2), expand=True)
        heading.add_column(ratio=1)
        heading.add_column(justify="right")
        amount = (
            f"{invoice.total:,.2f} {invoice.currency}"
            if invoice and invoice.total is not None
            else "amount unknown"
        )
        heading.add_row(
            Text(invoice.vendor or "(no vendor)", style="bold") if invoice else Text("(not extracted)"),
            Text(amount, style="bold"),
        )

        body: list = [heading, Rule(style="dim"), self._stages(result)]

        findings = self._findings(result)
        if findings is not None:
            body.extend([Text(), findings])

        body.extend([Text(), self._decision_block(result, style, label)])

        number = invoice.invoice_number if invoice and invoice.invoice_number else "no number"
        self.console.print()
        self.console.print(
            Panel(
                Group(*body),
                title=f"[bold]{number}[/bold] [dim]· {name}[/dim]",
                border_style=style,
            )
        )

    def _stages(self, result: RunResult) -> Table:
        table = Table.grid(padding=(0, 2))
        table.add_column(style="cyan", width=10)
        table.add_column()
        for entry in result.trace:
            stage, _, detail = entry.partition(": ")
            if len(detail) > 110:
                detail = detail[:107] + "..."
            table.add_row(stage, detail)
        return table

    def _findings(self, result: RunResult) -> Table | None:
        report = result.validation
        if report is None or not report.findings:
            return None

        order = {Severity.CRITICAL: 0, Severity.WARNING: 1, Severity.INFO: 2}
        table = Table(box=None, pad_edge=False, show_edge=False, header_style="dim")
        table.add_column("", width=3)
        table.add_column("Finding", style="bold", no_wrap=True)
        table.add_column("Detail")

        for finding in sorted(report.findings, key=lambda f: order[f.severity]):
            marker = {"critical": "✗", "warning": "!", "info": "·"}[finding.severity.value]
            style = SEVERITY_STYLE[finding.severity]
            table.add_row(
                Text(marker, style=style),
                Text(finding.code, style=style),
                Text(finding.message, style="" if finding.severity is Severity.CRITICAL else "dim"),
            )
        return table

    def _decision_block(self, result: RunResult, style: str, label: str) -> Group:
        approval = result.approval
        parts: list = [Text(label, style=f"bold {style}")]

        if approval:
            # The evidence footer is for the report, not the terminal.
            rationale = approval.final.rationale.split("\n\nEvidence gathered:")[0]
            parts.append(Text(rationale.strip(), style="dim"))
            if approval.reviewed_by_human:
                parts.append(Text("Decided by a controller at review", style="italic yellow"))
            if approval.overturned:
                parts.append(
                    Text(
                        f"Critique overturned the initial {approval.initial.decision.value} decision",
                        style="italic yellow",
                    )
                )
        if result.payment and result.payment.reference:
            parts.append(Text(f"Payment reference {result.payment.reference}", style="dim"))

        return Group(*parts)

    # -- batch -------------------------------------------------------------

    def batch_summary(self, results: list[RunResult], elapsed: float) -> None:
        table = Table(title="Run summary", title_style="bold", header_style="bold dim", expand=True)
        table.add_column("Invoice", no_wrap=True)
        table.add_column("Vendor", max_width=28)
        table.add_column("Amount", justify="right", no_wrap=True)
        table.add_column("Decision", no_wrap=True)
        table.add_column("Reason")

        for result in results:
            invoice = result.extraction.invoice if result.extraction else None
            style, label = DECISION_STYLE.get(result.decision, ("red", "ERROR"))
            reason = ""
            if result.validation and result.validation.critical:
                reason = result.validation.critical[0].code
                extra = len(result.validation.critical) - 1
                if extra:
                    reason += f" (+{extra} more)"
            elif result.approval and result.approval.rule_triggers:
                reason = result.approval.rule_triggers[0].split("[")[0]
            elif result.error:
                reason = result.error[:50]

            table.add_row(
                invoice.invoice_number if invoice and invoice.invoice_number else Path(result.source_path).name,
                (invoice.vendor if invoice and invoice.vendor else "—"),
                f"{invoice.total:,.2f} {invoice.currency}" if invoice and invoice.total is not None else "—",
                Text(label, style=style),
                Text(reason, style="dim"),
            )

        self.console.print()
        self.console.print(table)
        self.console.print(self._impact(results, elapsed))

    def _impact(self, results: list[RunResult], elapsed: float) -> Panel:
        """The business case, computed from the run.

        Straight-through processing is the number that matters: invoices that
        reached a final state without a person reading them. Held invoices still
        cost staff time; rejected ones cost far less than paying them would have.
        """
        total = len(results)
        approved = [r for r in results if r.decision is Decision.APPROVE]
        held = [r for r in results if r.decision is Decision.ESCALATE]
        rejected = [r for r in results if r.decision is Decision.REJECT]
        failed = [r for r in results if r.error]

        def amount(items) -> float:
            return sum(
                (r.extraction.invoice.total or 0.0)
                for r in items
                if r.extraction and r.extraction.invoice.total
            )

        def pct(n: int) -> str:
            return f"{n / total:.0%}" if total else "—"

        table = Table.grid(padding=(0, 2))
        table.add_column(style="dim", width=22)
        table.add_column(justify="right", width=10)
        table.add_column()

        table.add_row("Paid automatically", f"{len(approved)} · {pct(len(approved))}", Text(f"${amount(approved):,.2f}", style="green"))
        table.add_row("Held for a controller", f"{len(held)} · {pct(len(held))}", Text("needs a human", style="yellow"))
        table.add_row("Payment intercepted", f"{len(rejected)} · {pct(len(rejected))}", Text(f"${amount(rejected):,.2f} not paid", style="red"))
        if failed:
            table.add_row("Processing errors", str(len(failed)), Text("see log", style="red"))

        table.add_row("", "", "")
        touched = len(held) + len(failed)
        table.add_row(
            "Straight-through rate",
            f"{(total - touched) / total:.0%}" if total else "—",
            Text(f"{total - touched} of {total} invoices needed no human", style="bold"),
        )

        usage = sum(r.usage.calls for r in results)
        tokens = sum(r.usage.input_tokens + r.usage.output_tokens for r in results)
        engine = f"{usage} model call(s), {tokens:,} tokens" if usage else "no model calls (deterministic run)"
        table.add_row("Cost of automation", "", Text(engine, style="dim"))
        table.add_row("Wall clock", "", Text(f"{elapsed:.1f}s for {total} invoice(s)", style="dim"))

        return Panel(table, title="[bold]Business impact[/bold]", border_style="blue")


# --------------------------------------------------------------------------
# Human-in-the-loop review
# --------------------------------------------------------------------------


def prompt_review(invoice, validation, approval) -> Decision | None:
    """Ask a controller to settle an escalated invoice.

    Escalation already means "a person must decide this", so this is the one
    point in the pipeline where a human genuinely belongs. It shows why the
    invoice stopped and what the system thought, then takes the decision.

    Returns None when there is no terminal to ask -- tests, CI, and piped runs
    must not block waiting on input that will never come.
    """
    if not sys.stdin.isatty():
        return None

    console = Console()
    amount = f"{invoice.total:,.2f} {invoice.currency}" if invoice.total is not None else "unknown amount"

    body: list = [Text(f"{invoice.vendor or '(no vendor)'} · {amount}", style="bold")]

    if approval.rule_triggers:
        body.append(Text(f"\nWhy it stopped: {', '.join(approval.rule_triggers)}", style="yellow"))

    blocking = validation.critical or validation.warnings
    if blocking:
        for finding in blocking[:4]:
            body.append(Text(f"  • {finding.message}", style=SEVERITY_STYLE[finding.severity]))

    rationale = approval.final.rationale.split("\n\nEvidence gathered:")[0].strip()
    body.append(Text(f"\n{rationale}", style="dim"))

    console.print()
    console.print(Panel(Group(*body), title="[bold yellow]⏸ Needs your decision[/bold yellow]",
                        border_style="yellow"))

    choice = Prompt.ask(
        "  [a]pprove payment · [r]eject · [h]old for later",
        choices=["a", "r", "h"],
        default="h",
        console=console,
    )
    return {"a": Decision.APPROVE, "r": Decision.REJECT, "h": None}[choice]
