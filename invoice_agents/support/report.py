"""Self-contained HTML run report.

One file, no external assets, opens anywhere. It is the artifact a controller or
a reviewer actually looks at, so it leads with the business result and lets the
per-invoice reasoning be expanded on demand.

Colour follows the status palette (good / warning / critical) rather than a
categorical one, because the three outcomes are states, not series. Status colour
never carries meaning alone here: every outcome ships a glyph and a text label,
and the full table repeats every value, which is also the required relief for the
warning step sitting below 3:1 on the light surface.
"""

from __future__ import annotations

from datetime import datetime
from html import escape
from pathlib import Path

from .config import Settings
from .llm import LLMClient
from .models import Decision, RunResult, Severity

DECISION_META = {
    Decision.APPROVE: ("good", "✓", "Paid"),
    Decision.ESCALATE: ("warning", "⏸", "Held"),
    Decision.REJECT: ("critical", "✕", "Rejected"),
}

SEVERITY_META = {
    Severity.CRITICAL: ("critical", "✕"),
    Severity.WARNING: ("warning", "!"),
    Severity.INFO: ("muted", "·"),
}

CSS = """
*,*::before,*::after{box-sizing:border-box}
.viz-root{
  color-scheme:light;
  --surface-1:#fcfcfb; --plane:#f9f9f7;
  --ink:#0b0b0b; --ink-2:#52514e; --muted:#898781;
  --grid:#e1e0d9; --axis:#c3c2b7; --border:rgba(11,11,11,.10);
  --good:#0ca30c; --warning:#fab219; --critical:#d03b3b; --accent:#2a78d6;
}
@media (prefers-color-scheme:dark){
  :root:where(:not([data-theme="light"])) .viz-root{
    color-scheme:dark;
    --surface-1:#1a1a19; --plane:#0d0d0d;
    --ink:#fff; --ink-2:#c3c2b7; --muted:#898781;
    --grid:#2c2c2a; --axis:#383835; --border:rgba(255,255,255,.10);
  }
}
:root[data-theme="dark"] .viz-root{
  color-scheme:dark;
  --surface-1:#1a1a19; --plane:#0d0d0d;
  --ink:#fff; --ink-2:#c3c2b7; --muted:#898781;
  --grid:#2c2c2a; --axis:#383835; --border:rgba(255,255,255,.10);
}
body{margin:0;background:var(--plane);}
.viz-root{
  font-family:system-ui,-apple-system,"Segoe UI",sans-serif;
  background:var(--plane); color:var(--ink);
  padding:32px 24px 64px; min-height:100vh;
}
.wrap{max-width:1080px;margin:0 auto}
header.top{display:flex;justify-content:space-between;align-items:flex-start;gap:24px;margin-bottom:8px}
h1{font-size:20px;font-weight:600;margin:0}
.sub{color:var(--ink-2);font-size:13px;margin-top:4px}
.meta{color:var(--muted);font-size:12px;margin-top:12px;line-height:1.7}
.meta code{font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:11px}
button.theme{
  background:var(--surface-1);color:var(--ink-2);border:1px solid var(--border);
  border-radius:8px;padding:6px 12px;font:inherit;font-size:12px;cursor:pointer;flex:none;
}
section{margin-top:32px}
h2{font-size:13px;font-weight:600;color:var(--ink-2);margin:0 0 12px;letter-spacing:.02em}
.card{background:var(--surface-1);border:1px solid var(--border);border-radius:12px;padding:20px}

/* Hero — exactly one per view */
.hero{display:flex;align-items:baseline;gap:16px;flex-wrap:wrap}
.hero .figure{font-size:56px;font-weight:600;line-height:1;letter-spacing:-.02em}
.hero .caption{color:var(--ink-2);font-size:14px;max-width:46ch}

/* KPI row */
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(190px,1fr));gap:12px}
.tile{background:var(--surface-1);border:1px solid var(--border);border-radius:12px;padding:16px}
.tile .label{font-size:12px;color:var(--ink-2)}
.tile .value{font-size:28px;font-weight:600;margin-top:6px;line-height:1.1}
.tile .note{font-size:12px;color:var(--muted);margin-top:4px}

/* Part-to-whole: 2px surface gaps between segments */
.bar{display:flex;gap:2px;height:34px;margin:4px 0 14px;border-radius:6px;overflow:hidden;background:var(--surface-1)}
.seg{display:flex;align-items:center;justify-content:center;min-width:3px;
     font-size:12px;font-weight:600;color:#fff;font-variant-numeric:tabular-nums}
.seg.good{background:var(--good)} .seg.warning{background:var(--warning);color:#0b0b0b}
.seg.critical{background:var(--critical)}
.legend{display:flex;gap:20px;flex-wrap:wrap;font-size:13px;color:var(--ink-2)}
.legend .key{display:inline-flex;align-items:center;gap:7px}
.swatch{width:10px;height:10px;border-radius:3px;flex:none}
.swatch.good{background:var(--good)} .swatch.warning{background:var(--warning)}
.swatch.critical{background:var(--critical)}

/* Table view — the relief for status colour, and the accessible fallback */
.tablewrap{overflow-x:auto;margin:-4px -4px 0}
table{width:100%;border-collapse:collapse;font-size:13px;min-width:660px}
table td:first-child,table th:first-child{white-space:nowrap}
th{text-align:left;font-weight:600;color:var(--muted);font-size:11px;
   letter-spacing:.04em;text-transform:uppercase;padding:0 10px 8px;border-bottom:1px solid var(--grid)}
td{padding:9px 10px;border-bottom:1px solid var(--grid);vertical-align:top}
td.num{text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}
tr:last-child td{border-bottom:none}
.pill{display:inline-flex;align-items:center;gap:5px;font-size:12px;font-weight:600;white-space:nowrap}
.pill.good{color:var(--good)} .pill.warning{color:var(--warning)} .pill.critical{color:var(--critical)}
:root[data-theme="light"] .pill.warning,
:root:where(:not([data-theme="dark"])) .pill.warning{color:#8a5c00}
.mono{font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:12px}
.dim{color:var(--muted)}

/* Per-invoice detail */
details.inv{background:var(--surface-1);border:1px solid var(--border);border-radius:12px;margin-bottom:8px}
details.inv[open]{border-color:var(--axis)}
summary{padding:14px 18px;cursor:pointer;display:flex;align-items:center;gap:14px;list-style:none}
summary::-webkit-details-marker{display:none}
summary .name{font-weight:600;font-size:14px}
summary .vendor{color:var(--ink-2);font-size:13px;flex:1;min-width:0;
  overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
summary .amt{font-variant-numeric:tabular-nums;font-size:13px;color:var(--ink-2)}
.detail{padding:0 18px 18px;border-top:1px solid var(--grid);margin-top:2px;padding-top:16px}
.h3{font-size:11px;font-weight:600;color:var(--muted);letter-spacing:.04em;
    text-transform:uppercase;margin:18px 0 8px}
.h3:first-child{margin-top:0}
.stages{display:flex;flex-wrap:wrap;gap:8px}
.stage{background:var(--plane);border:1px solid var(--border);border-radius:7px;
       padding:6px 10px;font-size:12px}
.stage b{font-weight:600;color:var(--accent)}
ul.findings{list-style:none;margin:0;padding:0}
ul.findings li{display:flex;gap:10px;padding:5px 0;font-size:13px;align-items:baseline}
ul.findings .g{width:14px;flex:none;font-weight:700;text-align:center}
ul.findings .code{font-family:ui-monospace,SFMono-Regular,Menlo,monospace;
                  font-size:11px;font-weight:600;white-space:nowrap}
ul.findings .msg{color:var(--ink-2)}
ul.findings .ev{color:var(--muted);font-size:12px;display:block;margin-top:2px}
li.critical .g,li.critical .code{color:var(--critical)}
li.warning .g,li.warning .code{color:var(--warning)}
:root[data-theme="light"] li.warning .g,:root[data-theme="light"] li.warning .code,
:root:where(:not([data-theme="dark"])) li.warning .g,
:root:where(:not([data-theme="dark"])) li.warning .code{color:#8a5c00}
li.muted .g,li.muted .code{color:var(--muted)}
.rationale{font-size:13px;color:var(--ink-2);line-height:1.6;white-space:pre-wrap;margin:0}
.critique{border-left:2px solid var(--axis);padding-left:14px;margin-top:10px;
          font-size:12px;color:var(--muted);line-height:1.6;white-space:pre-wrap}
.flag{display:inline-block;background:var(--plane);border:1px solid var(--border);
      border-radius:5px;padding:2px 7px;font-size:11px;
      font-family:ui-monospace,SFMono-Regular,Menlo,monospace;margin:0 5px 5px 0;color:var(--ink-2)}
footer{margin-top:40px;color:var(--muted);font-size:12px;text-align:center}
@media print{button.theme{display:none} details.inv{break-inside:avoid}}
"""


def render(
    results: list[RunResult],
    settings: Settings,
    llm: LLMClient,
    elapsed: float,
    db_path: Path | str,
) -> str:
    """Build the full HTML document for a run."""
    total = len(results) or 1
    buckets = {d: [r for r in results if r.decision is d] for d in Decision}
    failed = [r for r in results if r.error]

    def amount(items: list[RunResult]) -> float:
        return sum(
            (r.extraction.invoice.total or 0.0)
            for r in items
            if r.extraction and r.extraction.invoice.total
        )

    approved, held, rejected = buckets[Decision.APPROVE], buckets[Decision.ESCALATE], buckets[Decision.REJECT]
    touched = len(held) + len(failed)
    straight_through = (len(results) - touched) / total

    calls = sum(r.usage.calls for r in results)
    tokens = sum(r.usage.input_tokens + r.usage.output_tokens for r in results)

    parts = [
        _head(),
        '<div class="viz-root"><div class="wrap">',
        _header(settings, llm, db_path, len(results), elapsed),
        _hero(straight_through, len(results) - touched, len(results)),
        _kpis(approved, held, rejected, amount, calls, tokens),
        _breakdown(approved, held, rejected, len(results)),
        _table(results),
        _details(results),
        "</div></div>",
        _script(),
        "</body></html>",
    ]
    return "\n".join(parts)


def write_report(
    path: Path | str,
    results: list[RunResult],
    settings: Settings,
    llm: LLMClient,
    elapsed: float,
    db_path: Path | str,
) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render(results, settings, llm, elapsed, db_path), encoding="utf-8")
    return path


# --------------------------------------------------------------------------
# Sections
# --------------------------------------------------------------------------


def _head() -> str:
    return (
        '<!doctype html><html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        "<title>Acme Corp · Invoice Processing Run</title>"
        f"<style>{CSS}</style></head><body>"
    )


def _header(settings, llm, db_path, count, elapsed) -> str:
    stamp = datetime.now().strftime("%d %b %Y, %H:%M")
    return f"""<header class="top">
  <div>
    <h1>Invoice processing run</h1>
    <div class="sub">Acme Corp · accounts payable automation</div>
    <div class="meta">
      {count} invoice(s) in {elapsed:.1f}s · {escape(stamp)}<br>
      Reasoning engine <code>{escape(llm.describe())}</code> ·
      inventory <code>{escape(str(db_path))}</code><br>
      Scrutiny threshold ${settings.policy.scrutiny_threshold:,.0f} ·
      hard ceiling ${settings.policy.hard_ceiling:,.0f} ·
      reference date {escape(settings.reference_date)} ·
      stock reservation {"on" if settings.reserve_stock else "off"}
    </div>
  </div>
  <button class="theme" onclick="toggleTheme()">Light / dark</button>
</header>"""


def _hero(rate: float, clean: int, total: int) -> str:
    return f"""<section><div class="card hero">
  <div class="figure">{rate:.0%}</div>
  <div class="caption">straight-through rate — {clean} of {total} invoices reached a
  final decision with no human involvement. The rest are held for a controller,
  with the specific question they need to answer stated on each.</div>
</div></section>"""


def _kpis(approved, held, rejected, amount, calls, tokens) -> str:
    engine = f"{calls} model call(s) · {tokens:,} tokens" if calls else "deterministic run · no model calls"
    return f"""<section><h2>Outcomes</h2><div class="kpis">
  <div class="tile"><div class="label">Paid automatically</div>
    <div class="value">${amount(approved):,.0f}</div>
    <div class="note">{len(approved)} invoice(s) settled</div></div>
  <div class="tile"><div class="label">Held for a controller</div>
    <div class="value">{len(held)}</div>
    <div class="note">${amount(held):,.0f} awaiting a decision</div></div>
  <div class="tile"><div class="label">Payment intercepted</div>
    <div class="value">${amount(rejected):,.0f}</div>
    <div class="note">{len(rejected)} invoice(s) not paid</div></div>
  <div class="tile"><div class="label">Cost of automation</div>
    <div class="value" style="font-size:18px;padding-top:8px">{escape(engine)}</div></div>
</div></section>"""


def _breakdown(approved, held, rejected, total) -> str:
    """Part-to-whole: one horizontal stacked bar, glyph + label on every segment."""
    total = total or 1
    rows = [("good", "✓", "Paid", len(approved)), ("warning", "⏸", "Held", len(held)),
            ("critical", "✕", "Rejected", len(rejected))]

    segments = "".join(
        f'<div class="seg {cls}" style="flex:{n}" '
        f'title="{label}: {n} of {total}">{n if n / total >= 0.08 else ""}</div>'
        for cls, _, label, n in rows
        if n
    )
    keys = "".join(
        f'<span class="key"><span class="swatch {cls}"></span>'
        f'<span class="pill {cls}">{glyph}</span> {label} · {n} ({n / total:.0%})</span>'
        for cls, glyph, label, n in rows
    )
    return f'<section><h2>Decision breakdown</h2><div class="card">' \
           f'<div class="bar">{segments}</div><div class="legend">{keys}</div></div></section>'


def _table(results: list[RunResult]) -> str:
    rows = []
    for result in results:
        invoice = result.extraction.invoice if result.extraction else None
        cls, glyph, label = DECISION_META.get(result.decision, ("critical", "!", "Error"))

        reason = ""
        if result.error:
            reason = result.error[:70]
        elif result.validation and result.validation.critical:
            codes = sorted({f.code for f in result.validation.critical})
            reason = ", ".join(codes[:2]) + (f" +{len(codes) - 2}" if len(codes) > 2 else "")
        elif result.approval and result.approval.rule_triggers:
            reason = result.approval.rule_triggers[0].split("[")[0]
        elif result.validation and result.validation.warnings:
            reason = result.validation.warnings[0].code

        amount = (
            f"{invoice.total:,.2f} {invoice.currency}"
            if invoice and invoice.total is not None
            else "—"
        )
        rows.append(
            f"<tr><td class='mono'>{escape(invoice.invoice_number if invoice and invoice.invoice_number else Path(result.source_path).name)}</td>"
            f"<td>{escape(invoice.vendor if invoice and invoice.vendor else '—')}</td>"
            f"<td class='dim'>{escape(Path(result.source_path).suffix.lstrip('.').upper())}</td>"
            f"<td class='num'>{escape(amount)}</td>"
            f"<td><span class='pill {cls}'>{glyph} {label}</span></td>"
            f"<td class='mono dim'>{escape(reason)}</td></tr>"
        )

    return f"""<section><h2>Every invoice</h2><div class="card"><div class="tablewrap">
<table><thead><tr>
<th>Invoice</th><th>Vendor</th><th>Format</th><th style="text-align:right">Amount</th>
<th>Outcome</th><th>Driver</th></tr></thead>
<tbody>{''.join(rows)}</tbody></table></div></div></section>"""


def _details(results: list[RunResult]) -> str:
    return '<section><h2>Reasoning, invoice by invoice</h2>' + "".join(
        _detail(result) for result in results
    ) + "</section>"


def _detail(result: RunResult) -> str:
    invoice = result.extraction.invoice if result.extraction else None
    cls, glyph, label = DECISION_META.get(result.decision, ("critical", "!", "Error"))
    name = invoice.invoice_number if invoice and invoice.invoice_number else Path(result.source_path).name
    amount = f"{invoice.total:,.2f} {invoice.currency}" if invoice and invoice.total is not None else "—"

    body: list[str] = []

    if result.error:
        body.append(f'<div class="h3">Error</div><p class="rationale">{escape(result.error)}</p>')

    if result.trace:
        stages = "".join(
            f'<div class="stage"><b>{escape(entry.split(": ")[0])}</b> '
            f'{escape(entry.partition(": ")[2])}</div>'
            for entry in result.trace
        )
        body.append(f'<div class="h3">Pipeline</div><div class="stages">{stages}</div>')

    if result.extraction:
        extraction = result.extraction
        note = (
            f"{extraction.method.value} · {extraction.source_format.value} · "
            f"attempt(s) {extraction.attempts} · confidence {extraction.confidence:.0%}"
        )
        body.append(f'<div class="h3">Extraction</div><p class="rationale">{escape(note)}</p>')
        if extraction.extraction_notes:
            notes = "".join(f'<span class="flag">{escape(n)}</span>' for n in extraction.extraction_notes)
            body.append(f"<div>{notes}</div>")

    if result.validation and result.validation.findings:
        order = {Severity.CRITICAL: 0, Severity.WARNING: 1, Severity.INFO: 2}
        items = []
        for finding in sorted(result.validation.findings, key=lambda f: order[f.severity]):
            style, marker = SEVERITY_META[finding.severity]
            evidence = f'<span class="ev">{escape(finding.evidence)}</span>' if finding.evidence else ""
            items.append(
                f'<li class="{style}"><span class="g">{marker}</span>'
                f'<span class="code">{escape(finding.code)}</span>'
                f'<span class="msg">{escape(finding.message)}{evidence}</span></li>'
            )
        body.append(f'<div class="h3">Validation findings</div><ul class="findings">{"".join(items)}</ul>')

    if result.approval:
        approval = result.approval
        triggers = "".join(f'<span class="flag">{escape(t)}</span>' for t in approval.rule_triggers)
        by_human = (
            '<span class="flag" style="border-color:var(--warning)">decided by a controller</span>'
            if approval.reviewed_by_human else ""
        )
        body.append(
            f'<div class="h3">Decision · {label}</div>'
            + (f"<div>{by_human}{triggers}</div>" if (triggers or by_human) else "")
            + f'<p class="rationale">{escape(approval.final.rationale)}</p>'
        )
        if approval.overturned and approval.initial:
            body.append(
                f'<p class="critique"><b>Critique overturned the first call.</b> '
                f'Initially {escape(approval.initial.decision.value)}: '
                f'{escape(approval.initial.rationale)}</p>'
            )
        if approval.critique:
            body.append(f'<div class="h3">Counter-argument considered</div>'
                        f'<p class="critique">{escape(approval.critique)}</p>')

    if result.payment:
        body.append(f'<div class="h3">Payment</div><p class="rationale">{escape(result.payment.message)}'
                    + (f'<br><span class="dim mono">{escape(result.payment.reference)}</span>'
                       if result.payment.reference else "")
                    + "</p>")

    return f"""<details class="inv">
  <summary>
    <span class="pill {cls}">{glyph} {label}</span>
    <span class="name mono">{escape(name)}</span>
    <span class="vendor">{escape(invoice.vendor if invoice and invoice.vendor else '—')}</span>
    <span class="amt">{escape(amount)}</span>
  </summary>
  <div class="detail">{''.join(body)}</div>
</details>"""


def _script() -> str:
    return """<script>
function toggleTheme(){
  var root=document.documentElement;
  var dark=root.getAttribute('data-theme')==='dark'
    || (!root.hasAttribute('data-theme') && matchMedia('(prefers-color-scheme: dark)').matches);
  root.setAttribute('data-theme', dark?'light':'dark');
}
</script>"""
