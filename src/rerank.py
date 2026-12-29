"""Person 2 - step 2: cross-encoder reranking of the hybrid top-20 (qwen3-reranker-0.6b via the API).

    from src.rerank import rerank_hits
    hits  = retrieve_hybrid(question, k=20)
    top5  = rerank_hits(question, hits)            # [{chunk, score (reranker), rank}], best first
    all20 = rerank_hits(question, hits, keep=None) # full reranked list (for metrics)

Scores are cached on disk (data/cache/rerank_<model>.pkl) per (model, question, passage), so every
(question, passage) pair is sent to the API only once, and an interrupted run resumes.
"""
from __future__ import annotations

import hashlib
import threading
from typing import Dict, List, Optional

from . import api_client, config
from .io_utils import load_pickle, save_pickle
from .schema import RetrievedChunk


class RerankCache:
    def __init__(self, model: str):
        self.model = model
        # one cache file per rerank mode, so scores from different modes never mix
        # (the plain /rerank mode keeps the original file name, so earlier caches stay valid)
        mode = api_client.rerank_mode()
        suffix = "" if mode in (None, "rerank") else f"_{mode}"
        self.path = api_client.CACHE_DIR / f"rerank_{model.replace('/', '_')}{suffix}.pkl"
        self.data: Dict[str, float] = load_pickle(self.path) if self.path.exists() else {}
        self._dirty = 0
        self.lock = threading.RLock()

    def key(self, question: str, text: str) -> str:
        return hashlib.sha1(f"{self.model}\x00{question}\x00{text}".encode("utf-8")).hexdigest()

    def save(self, force: bool = False) -> None:
        with self.lock:
            if self._dirty and (force or self._dirty >= 200):
                save_pickle(dict(self.data), self.path)
                self._dirty = 0


_caches: Dict[tuple, RerankCache] = {}
_caches_lock = threading.Lock()


def _cache(model: str) -> RerankCache:
    with _caches_lock:
        key = (model, api_client.rerank_mode())
        if key not in _caches:
            _caches[key] = RerankCache(model)
        return _caches[key]


def score_passages(question: str, texts: List[str], model: Optional[str] = None,
                   use_cache: bool = True) -> List[float]:
    """Reranker relevance score for each passage (same order as `texts`)."""
    model = model or config.RERANKER_MODEL
    if not (use_cache and api_client.CACHE_ENABLED):
        return api_client.rerank(question, texts, model=model)
    c = _cache(model)
    keys = [c.key(question, t) for t in texts]
    with c.lock:
        missing = [i for i, k in enumerate(keys) if k not in c.data]
    if missing:
        new = api_client.rerank(question, [texts[i] for i in missing], model=model)
        with c.lock:
            for i, s in zip(missing, new):
                c.data[keys[i]] = float(s)
            c._dirty += len(missing)
        c.save()
    with c.lock:
        return [c.data[k] for k in keys]


def flush_cache() -> None:
    for c in _caches.values():
        c.save(force=True)


def rerank_hits(question: str, hits: List[RetrievedChunk], keep: Optional[int] = config.RERANK_KEEP,
                model: Optional[str] = None, use_cache: bool = True) -> List[RetrievedChunk]:
    """Re-score `hits` with the cross-encoder; return them sorted by reranker score (ties keep the
    original hybrid order). `keep=None` returns all of them."""
    if not hits:
        return []
    scores = score_passages(question, [h["chunk"]["text"] for h in hits], model, use_cache)
    order = sorted(range(len(hits)), key=lambda i: (-scores[i], i))
    if keep is not None:
        order = order[:keep]
    return [{"chunk": hits[i]["chunk"], "score": scores[i], "rank": r + 1} for r, i in enumerate(order)]