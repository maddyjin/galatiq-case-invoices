"""Acme Corp automated invoice processing.

    invoice_agents/
      workflow/   the pipeline and its four steps: ingest, validate, approve, pay
      support/    the readers, parsers, database, model client, and reporting

Start at `workflow/pipeline.py` -- it reads top to bottom as the whole system.
"""

__version__ = "1.0.0"
