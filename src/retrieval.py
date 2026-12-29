"""Person 1 - steps 4-5: BM25, dense (API embeddings, default bge-m3 + FAISS), RRF fusion, and retrieve_hybrid.

Usage (Person 2 / Person 3):
    from src.retrieval import retrieve_hybrid
    hits = retrieve_hybrid("When did the Normans conquer England?", k=20)
    hits[0]["chunk"]["title"], hits[0]["chunk"]["para_idx"], hits[0]["score"]

Dense embeddings come from the model API (src/api_client.py); no Hugging Face download.
Indexes are built once by scripts/run_person1.py and loaded from data/indexes/<kb>/.
Nothing is rebuilt at query time.
"""
from __future__ import annotations

import re
from collections import Counter
from functools import lru_cache
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import sparse

from . import config
from .io_utils import load_json, load_pickle, save_json, save_pickle
from .schema import Chunk, RetrievedChunk

# ============================================================================ tokenization
_STOPWORDS = frozenset("""
a an and are as at be been but by can could did do does for from had has have he her his how i if in into is
it its of on or she so than that the their them then there these they this to was we were what when where
which who whom whose why will with would you your
""".split())
_TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> List[str]:
    """Lowercase, alphanumeric tokens, English stopwords removed. Used for docs and queries."""
    return [t for t in _TOKEN_RE.findall(text.lower()) if t not in _STOPWORDS]


# ============================================================================ BM25
class BM25Index:
    """BM25 built with rank_bm25 (BM25Okapi), stored as a sparse term-document matrix.

    Scores are identical to rank_bm25.BM25Okapi.get_scores (checked in tests/), but a
    query costs one sparse mat-vec instead of a Python loop over every document.
    """

    def __init__(self, ids: List[str], vocab: Dict[str, int], matrix: sparse.csr_matrix):
        self.ids, self.vocab, self.matrix = ids, vocab, matrix  # matrix: (n_docs, n_vocab)

    @classmethod
    def build(cls, chunks: Sequence[Chunk], k1: float = config.BM25_K1, b: float = config.BM25_B):
        from rank_bm25 import BM25Okapi

        corpus = [tokenize(c["text"]) for c in chunks]
        bm = BM25Okapi(corpus, k1=k1, b=b)
        vocab = {t: i for i, t in enumerate(sorted(bm.idf))}
        rows, cols, vals = [], [], []
        for d, (freqs, dl) in enumerate(zip(bm.doc_freqs, bm.doc_len)):
            norm = k1 * (1 - b + b * dl / bm.avgdl)
            for t, tf in freqs.items():
                rows.append(d)
                cols.append(vocab[t])
                vals.append(bm.idf[t] * tf * (k1 + 1) / (tf + norm))
        m = sparse.csr_matrix((vals, (rows, cols)), shape=(len(chunks), len(vocab)), dtype=np.float32)
        idx = cls([c["id"] for c in chunks], vocab, m)
        idx._okapi = bm  # kept only in memory, for the equality test
        return idx

    def scores(self, query: str) -> np.ndarray:
        counts = Counter(t for t in tokenize(query) if t in self.vocab)
        if not counts:
            return np.zeros(len(self.ids), dtype=np.float32)
        q = np.zeros(len(self.vocab), dtype=np.float32)
        for t, n in counts.items():
            q[self.vocab[t]] = n  # rank_bm25 counts repeated query terms
        return self.matrix @ q

    def search(self, query: str, n: int) -> Tuple[List[str], List[float]]:
        s = self.scores(query)
        n = min(n, len(s))
        top = np.argpartition(-s, n - 1)[:n]
        top = top[np.lexsort((top, -s[top]))]  # by score desc, ties by index (deterministic)
        return [self.ids[i] for i in top], [float(s[i]) for i in top]

    def save(self, path: Path) -> None:
        save_pickle({"ids": self.ids, "vocab": self.vocab, "matrix": self.matrix}, path)

    @classmethod
    def load(cls, path: Path) -> "BM25Index":
        d = load_pickle(path)
        return cls(d["ids"], d["vocab"], d["matrix"])


# ============================================================================ dense
Encoder = Callable[[List[str], bool], np.ndarray]  # (texts, is_query) -> L2-normalized float32


def api_encoder(model: Optional[str] = None) -> Encoder:
    """Embedding model served by the API (default config.EMBED_MODEL, e.g. bge-m3).

    Queries get the model's instruction prefix (config.EMBED_QUERY_PREFIX); passages are embedded as-is.
    Vectors come back L2-normalized, so FAISS inner product = cosine similarity.
    """
    model = model or config.EMBED_MODEL

    def encode(texts: List[str], is_query: bool) -> np.ndarray:
        from .api_client import embed
        if is_query:
            texts = [config.EMBED_QUERY_PREFIX.get(model, "") + t for t in texts]
        return embed(texts, model=model, show_progress=not is_query or len(texts) > 200)

    encode.model = model
    return encode


def _dense_files(directory: Path, model: str) -> Tuple[Path, Path]:
    tag = model.replace("/", "_")
    return directory / f"dense_{tag}.faiss", directory / f"dense_{tag}_ids.json"


class DenseIndex:
    """FAISS IndexFlatIP over normalized embeddings (exact cosine search). One index per embedding model."""

    def __init__(self, ids: List[str], index, encoder: Encoder, model: str):
        self.ids, self.index, self.encoder, self.model = ids, index, encoder, model

    @classmethod
    def build(cls, chunks: Sequence[Chunk], encoder: Optional[Encoder] = None,
              model: Optional[str] = None) -> "DenseIndex":
        import faiss
        model = model or getattr(encoder, "model", None) or config.EMBED_MODEL
        encoder = encoder or api_encoder(model)
        emb = encoder([c["text"] for c in chunks], False)
        index = faiss.IndexFlatIP(emb.shape[1])
        index.add(emb)
        return cls([c["id"] for c in chunks], index, encoder, model)

    def search_batch(self, queries: List[str], n: int) -> List[Tuple[List[str], List[float]]]:
        q = self.encoder(queries, True)
        scores, idx = self.index.search(q, min(n, len(self.ids)))
        return [([self.ids[i] for i in row if i >= 0], [float(s) for s, i in zip(srow, row) if i >= 0])
                for srow, row in zip(scores, idx)]

    def search(self, query: str, n: int) -> Tuple[List[str], List[float]]:
        return self.search_batch([query], n)[0]

    def save(self, directory: Path) -> None:
        import faiss
        directory.mkdir(parents=True, exist_ok=True)
        f_index, f_ids = _dense_files(directory, self.model)
        faiss.write_index(self.index, str(f_index))
        save_json({"ids": self.ids, "model": self.model, "dim": self.index.d}, f_ids, indent=None)

    @classmethod
    def exists(cls, directory: Path, model: Optional[str] = None) -> bool:
        return _dense_files(directory, model or config.EMBED_MODEL)[0].exists()

    @classmethod
    def load(cls, directory: Path, model: Optional[str] = None, encoder: Optional[Encoder] = None) -> "DenseIndex":
        import faiss
        model = model or config.EMBED_MODEL
        f_index, f_ids = _dense_files(directory, model)
        meta = load_json(f_ids)
        return cls(meta["ids"], faiss.read_index(str(f_index)), encoder or api_encoder(model), model)


# ============================================================================ fusion
def rrf_fuse(rankings: Sequence[Sequence[str]], k: int = config.RRF_K) -> Tuple[List[str], List[float]]:
    """Reciprocal Rank Fusion: score(d) = sum_r 1 / (k + rank_r(d)), rank 1-based."""
    score: Dict[str, float] = {}
    first_seen: Dict[str, int] = {}
    for ranking in rankings:
        for rank, cid in enumerate(ranking, start=1):
            score[cid] = score.get(cid, 0.0) + 1.0 / (k + rank)
            first_seen.setdefault(cid, len(first_seen))
    order = sorted(score, key=lambda c: (-score[c], first_seen[c]))
    return order, [score[c] for c in order]


# ============================================================================ retriever
class Retriever:
    """Loads one knowledge base ("dev" or "dev_train") and serves variants A, B, C."""

    def __init__(self, kb: str = "dev", encoder: Optional[Encoder] = None, load_dense: bool = True,
                 model: Optional[str] = None):
        self.kb = kb
        self.model = model or getattr(encoder, "model", None) or config.EMBED_MODEL
        self.dir = config.INDEX_DIR / kb
        chunks: List[Chunk] = load_json(config.KB_FILES[kb])
        self.by_id: Dict[str, Chunk] = {c["id"]: c for c in chunks}
        self.bm25 = BM25Index.load(self.dir / "bm25.pkl")
        self.dense: Optional[DenseIndex] = None
        if load_dense and DenseIndex.exists(self.dir, self.model):
            self.dense = DenseIndex.load(self.dir, self.model, encoder)

    def _wrap(self, ids: List[str], scores: List[float], k: int) -> List[RetrievedChunk]:
        return [{"chunk": self.by_id[c], "score": s, "rank": i + 1}
                for i, (c, s) in enumerate(zip(ids[:k], scores[:k]))]

    def _need_dense(self):
        if self.dense is None:
            raise RuntimeError(f"No dense index for {self.model} in {self.dir}. "
                               f"Run: python scripts/run_person1.py --kb {self.kb} --embed-model {self.model}")

    # ---- variant A
    def bm25_search(self, question: str, k: int = config.DEFAULT_K) -> List[RetrievedChunk]:
        return self._wrap(*self.bm25.search(question, k), k)

    # ---- variant B
    def dense_search(self, question: str, k: int = config.DEFAULT_K) -> List[RetrievedChunk]:
        self._need_dense()
        return self._wrap(*self.dense.search(question, k), k)

    # ---- variant C
    def hybrid_search(self, question: str, k: int = config.DEFAULT_K) -> List[RetrievedChunk]:
        self._need_dense()
        bm_ids, _ = self.bm25.search(question, config.FUSION_DEPTH)
        de_ids, _ = self.dense.search(question, config.FUSION_DEPTH)
        return self._wrap(*rrf_fuse([bm_ids, de_ids]), k)

    # ---- fast batch version for evaluation (ids only)
    def batch_ids(self, questions: List[str], variant: str, k: int = config.DEFAULT_K) -> List[List[str]]:
        if variant == "A":
            return [self.bm25.search(q, k)[0] for q in questions]
        self._need_dense()
        depth = k if variant == "B" else config.FUSION_DEPTH
        dense = [ids for ids, _ in self.dense.search_batch(questions, depth)]
        if variant == "B":
            return dense
        if variant == "C":
            return [rrf_fuse([self.bm25.search(q, depth)[0], d])[0][:k] for q, d in zip(questions, dense)]
        raise ValueError(variant)


@lru_cache(maxsize=2)
def get_retriever(kb: str = "dev") -> Retriever:
    return Retriever(kb)


# ============================================================================ public API (fixed names)
def retrieve_hybrid(question: str, k: int = config.DEFAULT_K, kb: str = "dev") -> List[RetrievedChunk]:
    """Variant C. Returns the top-k chunks as [{chunk, score (RRF), rank}], best first."""
    return get_retriever(kb).hybrid_search(question, k)


def retrieve_bm25(question: str, k: int = config.DEFAULT_K, kb: str = "dev") -> List[RetrievedChunk]:
    """Variant A."""
    return get_retriever(kb).bm25_search(question, k)


def retrieve_dense(question: str, k: int = config.DEFAULT_K, kb: str = "dev") -> List[RetrievedChunk]:
    """Variant B."""
    return get_retriever(kb).dense_search(question, k)
