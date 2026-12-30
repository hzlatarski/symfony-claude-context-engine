from __future__ import annotations

import json
import sys


def test_lifetime_includes_what_the_queries_cost(tmp_path, monkeypatch, capsys):
    """query.py only adds to a running total; the report used to leave it out."""
    import cost_report

    state, flushes = tmp_path / "state.json", tmp_path / "last-flush.json"
    state.write_text(json.dumps({"total_cost": 1.5}), encoding="utf-8")
    flushes.write_text(json.dumps({"flush_costs": [{"timestamp": 1, "cost_usd": 0.25}]}), encoding="utf-8")
    monkeypatch.setattr(cost_report, "STATE_FILE", state)
    monkeypatch.setattr(cost_report, "FLUSH_STATE_FILE", flushes)
    monkeypatch.setattr(sys, "argv", ["cost_report.py", "--all"])
    cost_report.main()
    assert "Total lifetime cost: $1.75" in capsys.readouterr().out
