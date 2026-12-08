"""Evaluation harness: golden-dataset metrics, CI regression gate, and experiments.

    python -m helpdesk.evals                 # run the golden set, fail if below thresholds
    python -m helpdesk.evals --experiments   # compare chunk sizes and embedders
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from helpdesk.agent import build_graph
from helpdesk.mcp_server import DEFAULT_KB_DIR
from helpdesk.rag import HashingEmbedder, KnowledgeBase
from helpdesk.tools import HelpdeskTools, TicketBackend

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DEFAULT_GOLDEN = DATA_DIR / "golden.json"
HARD_GOLDEN = DATA_DIR / "golden_hard.json"

THRESHOLDS = {"intent_accuracy": 0.90, "route_accuracy": 0.90, "retrieval_hit_at_3": 0.90}


@dataclass
class EvalReport:
    total: int
    intent_accuracy: float
    route_accuracy: float
    retrieval_hit_at_3: float
    failures: list[dict[str, Any]]

    def regressions(self, thresholds: dict[str, float] = THRESHOLDS) -> list[str]:
        return [
            f"{name} {getattr(self, name):.2f} < {minimum:.2f}"
            for name, minimum in thresholds.items()
            if getattr(self, name) < minimum
        ]


def load_golden(path: str | Path = DEFAULT_GOLDEN) -> list[dict[str, Any]]:
    data: list[dict[str, Any]] = json.loads(Path(path).read_text(encoding="utf-8"))
    return data


def _make_tools(kb: KnowledgeBase) -> HelpdeskTools:
    return HelpdeskTools(kb, TicketBackend("eval-key"), "eval-key")


def run_eval(kb: KnowledgeBase, cases: list[dict[str, Any]]) -> EvalReport:
    app = build_graph(_make_tools(kb))
    intent_ok = route_ok = retrieval_ok = 0
    retrieval_cases = 0
    failures: list[dict[str, Any]] = []
    for case in cases:
        out = app.invoke({"question": case["question"], "user": "eval"})
        docs = [h["doc"] for h in out.get("hits", [])]
        i = out["intent"] == case["expected_intent"]
        r = out["route"] == case["expected_route"]
        intent_ok += i
        route_ok += r
        d = True
        if case["expected_doc"] is not None:
            retrieval_cases += 1
            d = case["expected_doc"] in docs
            retrieval_ok += d
        if not (i and r and d):
            failures.append({"id": case["id"], "question": case["question"],
                             "got_intent": out["intent"], "got_route": out["route"], "docs": docs})
    n = len(cases)
    return EvalReport(
        total=n,
        intent_accuracy=intent_ok / n,
        route_accuracy=route_ok / n,
        retrieval_hit_at_3=retrieval_ok / retrieval_cases if retrieval_cases else 1.0,
        failures=failures,
    )


def retrieval_hit_rate(kb: KnowledgeBase, cases: list[dict[str, Any]], k: int) -> float:
    scored = [c for c in cases if c["expected_doc"] is not None]
    hits = sum(
        c["expected_doc"] in [h.chunk.doc for h in kb.search(c["question"], k=k)] for c in scored
    )
    return hits / len(scored)


def run_experiments(cases: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Grid over chunk size and embedder; reports hit@1 and hit@3 for each setting.

    Cases need only ``question`` and ``expected_doc``."""
    rows = []
    for name, make in (("hashing", lambda: HashingEmbedder(use_idf=False)),
                       ("hashing+idf", lambda: HashingEmbedder(use_idf=True))):
        for max_words in (30, 60, 90, 150):
            kb = KnowledgeBase.from_directory(DEFAULT_KB_DIR, embedder=make(), max_words=max_words)
            rows.append({"embedder": name, "max_words": max_words, "chunks": len(kb),
                         "hit@1": round(retrieval_hit_rate(kb, cases, 1), 3),
                         "hit@3": round(retrieval_hit_rate(kb, cases, 3), 3)})
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--golden", default=str(DEFAULT_GOLDEN))
    parser.add_argument("--report", default="eval_report.json")
    parser.add_argument("--experiments", action="store_true", help="compare chunk sizes/embedders")
    args = parser.parse_args(argv)

    cases = load_golden(args.golden)
    if args.experiments:
        # Hard paraphrases separate the settings; the easy set alone saturates at 1.0.
        cases = cases + load_golden(HARD_GOLDEN)
        print(f"{'embedder':<14}{'max_words':>10}{'chunks':>8}{'hit@1':>8}{'hit@3':>8}")
        for row in run_experiments(cases):
            print(f"{row['embedder']:<14}{row['max_words']:>10}{row['chunks']:>8}"
                  f"{row['hit@1']:>8}{row['hit@3']:>8}")
        return 0

    report = run_eval(KnowledgeBase.from_directory(DEFAULT_KB_DIR), cases)
    Path(args.report).write_text(json.dumps(asdict(report), indent=2), encoding="utf-8")
    print(f"cases={report.total} intent={report.intent_accuracy:.2f} "
          f"route={report.route_accuracy:.2f} retrieval@3={report.retrieval_hit_at_3:.2f}")
    for failure in report.failures:
        print("  FAIL", failure)
    problems = report.regressions()
    if problems:
        print("REGRESSION:", "; ".join(problems))
        return 1
    print("eval passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
