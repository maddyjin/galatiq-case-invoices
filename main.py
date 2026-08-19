#!/usr/bin/env python3
"""Acme Corp invoice processing — command line entry point.

    python main.py --invoice_path=data/invoices/invoice_1001.txt
    python main.py --all
    python main.py --all --offline --report runs/report.html

Runs with no API key: without a credential (or with --offline) the pipeline uses
deterministic parsers and the rule engine throughout, and says so in the header.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

from invoice_agents.support.config import DB_PATH, INVOICE_DIR, RUN_DIR, Settings
from invoice_agents.support.db import clear_transient, init_db
from invoice_agents.workflow.pipeline import run_invoice, to_run_result
from invoice_agents.support.llm import LLMClient, build_llm
from invoice_agents.support.models import LLMUsage, RunResult, SourceFormat
from invoice_agents.support.console import ConsoleReporter, prompt_review
from invoice_agents.support.report import write_report

SUPPORTED = {".pdf", ".txt", ".json", ".csv", ".xml"}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="main.py",
        description="Process supplier invoices end to end: ingest, validate, approve, pay.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""examples:
  python main.py --invoice_path=data/invoices/invoice_1003.txt
  python main.py --all
  python main.py --all --reserve-stock      # let invoices compete for real stock
  python main.py --all --offline            # no model calls at all
""",
    )
    source = parser.add_argument_group("input")
    source.add_argument("--invoice_path", "--invoice-path", dest="invoice_path",
                        help="Process a single invoice file")
    source.add_argument("--all", action="store_true",
                        help=f"Process every invoice in {INVOICE_DIR}")
    source.add_argument("--every-file", action="store_true",
                        help="With --all, also process PDF/text duplicates of the same invoice "
                             "(demonstrates duplicate detection)")

    engine = parser.add_argument_group("engine")
    engine.add_argument("--offline", action="store_true",
                        help="Deterministic only; never call a model")
    engine.add_argument("--model", default=None, help="Anthropic model id")
    engine.add_argument("--reference-date", default=None,
                        help="Treat this ISO date as today when checking due dates")

    policy = parser.add_argument_group("policy")
    policy.add_argument("--reserve-stock", action="store_true",
                        help="Reserve stock across the batch so invoices compete for inventory")
    policy.add_argument("--review", action="store_true",
                        help="Stop and ask before settling any invoice the pipeline escalates")
    policy.add_argument("--scrutiny-threshold", type=float, default=None,
                        help="Amount above which an invoice needs VP scrutiny")

    state = parser.add_argument_group("state")
    state.add_argument("--keep-ledger", action="store_true",
                       help="Carry the ledger over from previous runs, so a re-run of the "
                            "same invoice is detected as a duplicate")
    state.add_argument("--db", default=str(DB_PATH), help="Path to the inventory database")

    output = parser.add_argument_group("output")
    output.add_argument("--report", default=None, help="Write the HTML report here")
    output.add_argument("--no-report", action="store_true", help="Skip the HTML report")
    output.add_argument("--json", action="store_true", help="Print results as JSON to stdout")
    output.add_argument("--quiet", action="store_true", help="Suppress per-invoice output")
    output.add_argument("-v", "--verbose", action="store_true", help="Debug logging")
    return parser


def collect_invoices(directory: Path, every_file: bool) -> list[Path]:
    """One file per invoice, preferring the PDF when a text companion exists.

    Three invoices ship as both a PDF and a text/JSON twin. Processing both would
    report the same invoice twice, so the PDF wins by default -- it is the harder
    input and matches how invoices actually arrive. `--every-file` processes both,
    which is a live demonstration of duplicate detection.
    """
    files = sorted(path for path in directory.iterdir() if path.suffix.lower() in SUPPORTED)
    if every_file:
        return files

    by_stem: dict[str, Path] = {}
    for path in files:
        chosen = by_stem.get(path.stem)
        if chosen is None or (path.suffix.lower() == ".pdf" and chosen.suffix.lower() != ".pdf"):
            by_stem[path.stem] = path
    return [by_stem[stem] for stem in sorted(by_stem)]


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
    )

    if not args.invoice_path and not args.all:
        build_parser().print_help()
        return 2

    settings = Settings(
        model=args.model or Settings().model,
        offline=args.offline,
        reserve_stock=args.reserve_stock,
        reference_date=args.reference_date or Settings().reference_date,
    )
    if args.scrutiny_threshold is not None:
        from dataclasses import replace

        settings = replace(settings, policy=replace(settings.policy, scrutiny_threshold=args.scrutiny_threshold))

    db_path = Path(args.db)
    init_db(db_path)
    # Every run starts from known state so results are reproducible. Without this,
    # poking at a single invoice after a batch reports it as a duplicate of itself,
    # which reads as a bug. --keep-ledger opts into the accumulating behaviour, and
    # --every-file shows duplicate detection within a single run.
    if not args.keep_ledger:
        clear_transient(db_path)

    llm = build_llm(settings)

    if args.invoice_path:
        path = Path(args.invoice_path)
        if not path.exists():
            print(f"error: no such file: {path}", file=sys.stderr)
            return 1
        paths = [path]
    else:
        if not INVOICE_DIR.exists():
            print(f"error: invoice directory not found: {INVOICE_DIR}", file=sys.stderr)
            return 1
        paths = collect_invoices(INVOICE_DIR, args.every_file)

    if not paths:
        print("error: no invoices to process", file=sys.stderr)
        return 1

    # Only wire the prompt when asked; without it escalations are logged, as before.
    review = prompt_review if args.review else None

    reporter = ConsoleReporter(quiet=args.quiet or args.json)
    reporter.header(settings, llm, db_path, len(paths))

    results: list[RunResult] = []
    started = time.perf_counter()

    for path in paths:
        before = (llm.usage.calls, llm.usage.input_tokens, llm.usage.output_tokens)
        try:
            state, elapsed = run_invoice(path, settings, llm, db_path, review)
            usage = LLMUsage(
                calls=llm.usage.calls - before[0],
                input_tokens=llm.usage.input_tokens - before[1],
                output_tokens=llm.usage.output_tokens - before[2],
            )
            result = to_run_result(state, elapsed, usage)
        except Exception as exc:  # noqa: BLE001 - one bad invoice must not stop the batch
            logging.exception("Failed to process %s", path)
            result = RunResult(
                source_path=str(path),
                source_format=SourceFormat(path.suffix.lstrip(".").lower())
                if path.suffix.lstrip(".").lower() in {f.value for f in SourceFormat}
                else SourceFormat.UNKNOWN,
                error=f"{type(exc).__name__}: {exc}",
            )

        results.append(result)
        reporter.invoice_result(result)

    elapsed = time.perf_counter() - started

    if args.json:
        print(json.dumps([r.model_dump(mode="json") for r in results], indent=2))
    elif len(results) > 1:
        reporter.batch_summary(results, elapsed)

    if not args.no_report:
        target = Path(args.report) if args.report else RUN_DIR / f"report-{time.strftime('%Y%m%d-%H%M%S')}.html"
        written = write_report(target, results, settings, llm, elapsed, db_path)
        if not args.json:
            reporter.console.print(f"\n[dim]Report written to[/dim] [link=file://{written.resolve()}]{written}[/link]")

    return 1 if any(r.error for r in results) else 0


if __name__ == "__main__":
    sys.exit(main())
