"""The invoice workflow: four steps and the graph that orders them.

    ingest  ->  validate  ->  approve  ->  pay

Each step is one file. `pipeline.py` wires them into a LangGraph state machine
and owns the only loop (ingest re-runs when the critique rejects its output).
Everything these steps rely on lives in `invoice_agents.support`.
"""
