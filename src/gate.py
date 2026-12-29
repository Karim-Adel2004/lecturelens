"""Person 2 - step 5: the final retrieval + refusal function (handoff to Person 3).

    from src.gate import retrieve_and_gate
    out = retrieve_and_gate("When did the Normans conquer England?")
    out["chunks"]      # top-5 [{chunk, score (reranker), rank}]
    out["best_score"]  # highest reranker score
    out["refuse"]      # True -> answer config.REFUSAL_TEXT without calling the LLM

The threshold is read from results/gate_threshold.json, written by scripts/run_person2.py
(tuned on the TUNING set only).
"""
from __future__ import annotations

from functools import lru_cache
from typing import Optional

from . import config
from .io_utils import load_json
from .rerank import rerank_hits
from .retrieval import retrieve_hybrid
from .schema import GateResult

THRESHOLD_FILE = config.RESULTS_DIR / "gate_threshold.json"


@lru_cache(maxsize=4)
def get_threshold(kb: str = "dev") -> float:
    if not THRESHOLD_FILE.exists():
        raise RuntimeError("No tuned threshold yet. Run: python scripts/run_person2.py")
    info = load_json(THRESHOLD_FILE)
    if kb not in info:
        raise RuntimeError(f"No threshold for kb={kb!r}. Run: python scripts/run_person2.py --kb {kb}")
    return float(info[kb]["threshold"])


def gate_decision(best_score: float, threshold: float) -> bool:
    """True = refuse. Refuse when the best reranker score is below the threshold."""
    return best_score < threshold


def retrieve_and_gate(question: str, kb: str = "dev", threshold: Optional[float] = None) -> GateResult:
    hits = retrieve_hybrid(question, k=config.DEFAULT_K, kb=kb)
    top = rerank_hits(question, hits, keep=config.RERANK_KEEP)
    best = top[0]["score"] if top else float("-inf")
    thr = get_threshold(kb) if threshold is None else threshold
    return {"chunks": top, "best_score": best, "refuse": gate_decision(best, thr)}
