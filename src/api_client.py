"""Day 0 shared API client (OpenAI-compatible). Used by all three people.

    from src.api_client import embed, chat, rerank, list_models

- OpenAI-compatible REST (same endpoints as the official `openai` client with
  base_url="https://your-api-host/v1"): /chat/completions, /embeddings, /models.
- The API key comes from LECTURELENS_API_KEY (or OPENAI_API_KEY) in the environment or a .env file.
  Never write it in code.
- Thread-safe (one HTTP session per thread), so Person 3 can run several LLM calls in parallel.
- Retries on 429 / 5xx / network errors with exponential backoff (honours Retry-After).
- embed() keeps an on-disk cache per model (data/cache/emb_<model>.pkl), so the same text is
  never sent twice and a crash halfway through indexing resumes where it stopped.
"""
from __future__ import annotations

import hashlib
import os
import json
import math
import random
import re
import threading
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

from . import config
from .io_utils import load_pickle, save_pickle

CACHE_DIR = config.DATA_DIR / "cache"
CACHE_ENABLED = True   # set False (e.g. via no_cache()) to measure real API latency


class no_cache:
    """with no_cache(): ...   -> every embed / rerank call goes to the API (used for latency)."""
    def __enter__(self):
        global CACHE_ENABLED
        self._old, CACHE_ENABLED = CACHE_ENABLED, False

    def __exit__(self, *exc):
        global CACHE_ENABLED
        CACHE_ENABLED = self._old


# ============================================================================ key / session
def _load_dotenv() -> None:
    config.load_dotenv()  # already done when config was imported; kept for callers of the old name


def get_api_key() -> str:
    _load_dotenv()
    key = (os.environ.get(config.API_KEY_ENV) or os.environ.get("OPENAI_API_KEY") or "").strip()
    if not key:
        raise RuntimeError(
            f"No API key. Set the {config.API_KEY_ENV} environment variable or create a .env file "
            f"in the project root with:  {config.API_KEY_ENV}=your-key")
    return key


def _url(path: str) -> str:
    base = config.API_BASE_URL.strip().rstrip("/")
    if not base:
        raise RuntimeError("No API address. Add this line to the .env file in the project root:  "
                           "LECTURELENS_API_BASE=https://your-api-host/v1")
    return base + path


_local = threading.local()


class APIError(RuntimeError):
    def __init__(self, msg: str, status: int = 0):
        super().__init__(msg)
        self.status = status


def _session():
    import requests
    if not hasattr(_local, "s"):
        _local.s = requests.Session()
    return _local.s


def _post(path: str, payload: dict) -> dict:
    """POST with retries. Returns the parsed JSON."""
    import requests

    url = _url(path)
    headers = {"Authorization": f"Bearer {get_api_key()}", "Content-Type": "application/json"}
    last = None
    for attempt in range(config.API_MAX_RETRIES):
        try:
            r = _session().post(url, json=payload, headers=headers, timeout=config.API_TIMEOUT_S)
            if r.status_code == 200:
                return r.json()
            last = f"HTTP {r.status_code}: {r.text[:300]}"
            if r.status_code not in (408, 409, 429) and r.status_code < 500:
                raise APIError(f"{url} -> {last}", r.status_code)  # 4xx other than rate limit: no retry
            wait = float(r.headers.get("Retry-After", 0)) or 2 ** attempt
        except (requests.ConnectionError, requests.Timeout) as e:
            last, wait = repr(e), 2 ** attempt
        time.sleep(min(wait, 60) + random.random())
    raise APIError(f"{url} failed after {config.API_MAX_RETRIES} attempts: {last}")


def list_models() -> List[str]:
    import requests
    r = requests.get(_url("/models"),
                     headers={"Authorization": f"Bearer {get_api_key()}"}, timeout=config.API_TIMEOUT_S)
    r.raise_for_status()
    return [m["id"] for m in r.json()["data"]]


# ============================================================================ embeddings
# Cache layout: data/cache/emb_<model>/part_*.pkl (each part = the vectors added by one call).
# Loaded into memory once per process; new vectors are written as a new small part, so nothing large
# is ever re-read or re-written. Thread-safe.
_emb_mem: Dict[str, Dict[str, np.ndarray]] = {}
_emb_lock = threading.RLock()


def _key(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


def _normalize(m: np.ndarray) -> np.ndarray:
    return (m / (np.linalg.norm(m, axis=1, keepdims=True) + 1e-12)).astype(np.float32)


def _emb_dir(model: str) -> Path:
    return CACHE_DIR / f"emb_{model.replace('/', '_')}"


def _emb_cache(model: str) -> Dict[str, np.ndarray]:
    with _emb_lock:
        if model not in _emb_mem:
            mem: Dict[str, np.ndarray] = {}
            legacy = CACHE_DIR / f"emb_{model.replace('/', '_')}.pkl"   # single-file cache of older versions
            if legacy.exists():
                mem.update(load_pickle(legacy))
            d = _emb_dir(model)
            parts = sorted(d.glob("part_*.pkl")) if d.exists() else []
            for p in parts:
                mem.update(load_pickle(p))
            if len(parts) > 200:  # compact many small parts into one (written before the old ones are removed)
                save_pickle(mem, d / f"part_{time.time_ns()}_compact.pkl")
                for p in parts:
                    p.unlink()
            _emb_mem[model] = mem
        return _emb_mem[model]


def _emb_persist(model: str, items: Dict[str, np.ndarray]) -> None:
    if items:
        save_pickle(items, _emb_dir(model) / f"part_{time.time_ns()}_{threading.get_ident()}.pkl")


def embed(texts: Sequence[str], model: Optional[str] = None, use_cache: bool = True,
          batch_size: int = config.EMBED_BATCH_SIZE, show_progress: bool = True) -> np.ndarray:
    """Embed texts with the API. Returns L2-normalized float32 (n, dim), so inner product = cosine."""
    model = model or config.EMBED_MODEL
    use_cache = use_cache and CACHE_ENABLED
    cache = _emb_cache(model) if use_cache else {}
    local: Dict[str, np.ndarray] = {}

    with _emb_lock:
        todo = list(dict.fromkeys(t for t in texts if _key(t) not in cache))
    t0, done, pending = time.perf_counter(), 0, {}
    for i in range(0, len(todo), batch_size):
        batch = todo[i:i + batch_size]
        resp = _post("/embeddings", {"model": model, "input": batch})
        rows = sorted(resp["data"], key=lambda d: d["index"])
        for t, row in zip(batch, rows):
            vec = np.asarray(row["embedding"], dtype=np.float32)
            local[_key(t)] = vec
            pending[_key(t)] = vec
        done += len(batch)
        if use_cache and (i // batch_size) % 20 == 19:   # checkpoint every 20 batches
            with _emb_lock:
                cache.update(pending)
                _emb_persist(model, pending)
            pending = {}
        if show_progress and len(todo) > batch_size:
            print(f"\r[embed {model}] {done}/{len(todo)}  {time.perf_counter() - t0:.0f}s", end="", flush=True)
    if show_progress and len(todo) > batch_size:
        print()
    if use_cache and pending:
        with _emb_lock:
            cache.update(pending)
            _emb_persist(model, pending)
    with _emb_lock:
        return _normalize(np.stack([local.get(_key(t), cache.get(_key(t))) for t in texts]))


# ============================================================================ chat (Person 3)
_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)


def clean_text(text: str) -> str:
    """Remove <think>...</think> blocks that some reasoning models put in the content."""
    text = _THINK_RE.sub("", text or "")
    if "</think>" in text:  # opening tag cut off
        text = text.split("</think>", 1)[1]
    return text.strip()


def chat_full(messages: List[dict], model: Optional[str] = None, temperature: float = 0.0,
              max_tokens: int = 1024, **extra) -> dict:
    """Raw /chat/completions response (OpenAI format)."""
    return _post("/chat/completions", {"model": model or config.LLM_MODEL, "messages": messages,
                                       "temperature": temperature, "max_tokens": max_tokens, **extra})


def chat(messages: List[dict], model: Optional[str] = None, temperature: float = 0.0,
         max_tokens: int = 1024, **extra) -> str:
    """OpenAI-style chat completion. Returns the assistant text (reasoning blocks removed).

    max_tokens is generous because reasoning models (gpt-oss, qwen3) spend tokens before answering.
    """
    resp = chat_full(messages, model, temperature, max_tokens, **extra)
    return clean_text(resp["choices"][0]["message"].get("content") or "")


def parse_json(text: str):
    """First JSON object or array found in an LLM reply (tolerates ```json fences and extra text)."""
    text = clean_text(text)
    for opener, closer in (("{", "}"), ("[", "]")):
        i = text.find(opener)
        while i != -1:
            depth = 0
            for j in range(i, len(text)):
                depth += {opener: 1, closer: -1}.get(text[j], 0)
                if depth == 0:
                    try:
                        return json.loads(text[i:j + 1])
                    except json.JSONDecodeError:
                        break
            i = text.find(opener, i + 1)
    raise ValueError(f"no JSON found in: {text[:200]!r}")


# ============================================================================ rerank (Person 2)
# The API docs list chat, embeddings and responses, but no rerank endpoint, so rerank() tries,
# in order, and remembers the first mode that works:
#   "rerank" POST /rerank  {model, query, documents}            (vLLM / Jina / Cohere format)
#   "score"  POST /score   {model, text_1: query, text_2: docs} (vLLM score API)
#   "chat"   the official Qwen3-Reranker prompt through /chat/completions: the model answers
#            "yes"/"no" and the score is P(yes) / (P(yes) + P(no)) from logprobs (1/0 without logprobs)
#   "rerank_qwen" POST /rerank with the Qwen3-Reranker chat template around query and documents
# Force a mode with LECTURELENS_RERANK_MODE=rerank|rerank_qwen|score|chat.
_rerank_mode: Optional[str] = os.environ.get("LECTURELENS_RERANK_MODE") or None

_QWEN_RERANK_SYSTEM = ('Judge whether the Document meets the requirements based on the Query and the Instruct '
                       'provided. Note that the answer can only be "yes" or "no".')
_QWEN_RERANK_INSTRUCT = "Given a web search query, retrieve relevant passages that answer the query"


def _rerank_endpoint(query: str, documents: List[str], model: str) -> List[float]:
    resp = _post("/rerank", {"model": model, "query": query, "documents": documents})
    scores = [0.0] * len(documents)
    for r in resp.get("results", resp.get("data", [])):
        scores[r["index"]] = float(r.get("relevance_score", r.get("score", 0.0)))
    return scores


# Qwen3-Reranker is a causal LM scored on P("yes"). Served through /rerank it only behaves like the
# model card when query and document carry its chat template (see the vLLM qwen3_reranker example).
_QWEN_PREFIX = ("<|im_start|>system\n" + 'Judge whether the Document meets the requirements based on the Query and the '
                'Instruct provided. Note that the answer can only be "yes" or "no".' + "<|im_end|>\n<|im_start|>user\n")
_QWEN_SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


def _rerank_qwen_template(query: str, documents: List[str], model: str) -> List[float]:
    q = f"{_QWEN_PREFIX}<Instruct>: {_QWEN_RERANK_INSTRUCT}\n<Query>: {query}\n"
    docs = [f"<Document>: {d}{_QWEN_SUFFIX}" for d in documents]
    return _rerank_endpoint(q, docs, model)


def _score_endpoint(query: str, documents: List[str], model: str) -> List[float]:
    resp = _post("/score", {"model": model, "text_1": query, "text_2": documents})
    scores = [0.0] * len(documents)
    for r in resp["data"]:
        scores[r["index"]] = float(r["score"])
    return scores


def _chat_yes_prob(query: str, doc: str, model: str) -> float:
    messages = [{"role": "system", "content": _QWEN_RERANK_SYSTEM},
                {"role": "user", "content": f"<Instruct>: {_QWEN_RERANK_INSTRUCT}\n<Query>: {query}\n<Document>: {doc}"}]
    resp = chat_full(messages, model=model, max_tokens=1, logprobs=True, top_logprobs=10)
    choice = resp["choices"][0]
    try:
        top = choice["logprobs"]["content"][0]["top_logprobs"]
        p = {"yes": 0.0, "no": 0.0}
        for t in top:
            tok = t["token"].strip().lower()
            if tok in p:
                p[tok] += math.exp(t["logprob"])
        if p["yes"] + p["no"] > 0:
            return p["yes"] / (p["yes"] + p["no"])
    except (KeyError, IndexError, TypeError):
        pass
    return 1.0 if clean_text(choice["message"].get("content") or "").lower().startswith("yes") else 0.0


def _chat_rerank(query: str, documents: List[str], model: str, workers: int = 8) -> List[float]:
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=min(workers, len(documents))) as ex:
        return list(ex.map(lambda d: _chat_yes_prob(query, d, model), documents))


_RERANK_FNS = {"rerank": _rerank_endpoint, "rerank_qwen": _rerank_qwen_template,
               "score": _score_endpoint, "chat": _chat_rerank}


def rerank_mode() -> Optional[str]:
    return _rerank_mode


def rerank(query: str, documents: List[str], model: Optional[str] = None) -> List[float]:
    """Relevance score per document (same order as `documents`). Higher = more relevant."""
    global _rerank_mode
    model = model or config.RERANKER_MODEL
    if _rerank_mode:
        return _RERANK_FNS[_rerank_mode](query, documents, model)
    errors = []
    for mode in ("rerank", "score", "chat"):
        try:
            out = _RERANK_FNS[mode](query, documents, model)
            _rerank_mode = mode
            return out
        except (APIError, KeyError, ValueError) as e:
            errors.append(f"{mode}: {str(e)[:150]}")
    raise APIError("No rerank mode worked:\n  " + "\n  ".join(errors))