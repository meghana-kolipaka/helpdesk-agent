from __future__ import annotations

import json

from helpdesk.evals import EvalReport, load_golden, main, run_eval


def test_golden_set_meets_thresholds(kb) -> None:
    report = run_eval(kb, load_golden())
    assert report.regressions() == [], report.failures
    assert report.total >= 15


def test_regressions_are_reported() -> None:
    report = EvalReport(total=10, intent_accuracy=0.5, route_accuracy=1.0,
                        retrieval_hit_at_3=0.95, failures=[])
    assert report.regressions() == ["intent_accuracy 0.50 < 0.90"]


def test_main_returns_zero_on_pass(tmp_path) -> None:
    assert main(["--report", str(tmp_path / "r.json")]) == 0
    assert json.loads((tmp_path / "r.json").read_text())["total"] >= 15


def test_main_fails_the_build_on_regression(tmp_path) -> None:
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps([{
        "id": "x", "question": "How do I connect to the VPN?", "expected_intent": "password_reset",
        "expected_doc": "vpn_access.md", "expected_route": "answer"}]))
    assert main(["--golden", str(bad), "--report", str(tmp_path / "r.json")]) == 1
