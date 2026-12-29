"""Person 3 - task 1: LLM wrapper and grounded prompt.

    from src.generation import generate_answer
    out = generate_answer(question, retrieve_and_gate(question))
    out["answer"]          # what the user sees (with validated citations), or the refusal text
    out["short_answer"]    # answer span used for EM/F1 ("" when refused)
    out["refused"], out["refused_by"]   # "gate" | "llm" | None
    out["cited_ids"]       # validated citations (chunk ids)

The LLM is swappable: everything model-specific is the `model` argument (default config.LLM_MODEL).
The prompt and output format do not depend on the model.
"""
from __future__ import annotations

import re
import time
from typing import List, Optional, Sequence

from . import api_client, config
from .citations import check_citations
from .schema import Chunk, GateResult, RetrievedChunk, citation

SYSTEM_PROMPT = f"""You answer questions using ONLY the context passages provided. You are precise and brief.

Rules:
1. Use only the provided context. Never use outside knowledge.
2. Give the shortest exact answer: copy the answer span from the context (a name, number, date or short phrase), not a full sentence.
3. After the answer, cite the passage it comes from exactly as it is labelled, in the form [Title, paragraph N].
4. If the context does not contain the answer, reply with exactly: {config.REFUSAL_TEXT}
   Do not guess. Questions can look related to a passage without being answered by it; if the exact fact asked for is not stated, refuse.
5. Output a single line, in the format:  Answer: <short answer> [Title, paragraph N]
   or exactly:  {config.REFUSAL_TEXT}

Example
Context:
[Solar_System, paragraph 4] The Sun contains 99.86% of the system's known mass.
Question: What share of the Solar System's mass is in the Sun?
Output: Answer: 99.86% [Solar_System, paragraph 4]

Example
Context:
[Solar_System, paragraph 4] The Sun contains 99.86% of the system's known mass.
Question: What share of the Solar System's mass is in Jupiter?
Output: {config.REFUSAL_TEXT}"""


def format_context(chunks: Sequence[Chunk]) -> str:
    return "\n\n".join(f"{citation(c)} {c['text']}" for c in chunks)


def build_messages(question: str, chunks: Sequence[Chunk]) -> List[dict]:
    user = f"Context:\n{format_context(chunks)}\n\nQuestion: {question}\nOutput:"
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]


_REFUSAL_PATTERNS = [re.escape(config.REFUSAL_TEXT.rstrip(".").lower()), r"\bnot[ _]covered\b",
                     r"\bnot (?:mentioned|stated|provided|found|contained) in the (?:context|passages)\b",
                     r"\bcontext does not (?:contain|mention|state|say)\b", r"\bcannot be answered\b"]
_REFUSAL_RE = re.compile("|".join(_REFUSAL_PATTERNS), re.IGNORECASE)


def is_refusal(text: str) -> bool:
    return bool(_REFUSAL_RE.search(text or "")) or not (text or "").strip()


def extract_short_answer(answer_with_citations: str) -> str:
    """Answer span for EM/F1: drop citations, the 'Answer:' label, quotes and trailing punctuation."""
    from .metrics import strip_citations
    t = answer_with_citations.strip().splitlines()[0] if answer_with_citations.strip() else ""
    t = re.sub(r"^\s*(?:output|answer)\s*:\s*", "", t, flags=re.IGNORECASE)
    t = strip_citations(t)
    t = re.sub(r"\[[^\[\]]*\]", " ", t)  # any leftover bracket (e.g. removed invalid citation)
    t = " ".join(t.split())
    prev = None
    while t != prev:  # strip quotes / markdown / trailing punctuation in any order:  "in 1066".  -> in 1066
        prev = t
        t = t.strip(" \"'`*").rstrip(".;,:")
    return t


def generate_answer(question: str, gate: GateResult, model: Optional[str] = None,
                    use_gate: bool = True) -> dict:
    """Full answer step for one question. If the gate refused (and use_gate), no LLM call is made."""
    model = model or config.LLM_MODEL
    hits: List[RetrievedChunk] = gate["chunks"]
    chunks = [h["chunk"] for h in hits]
    base = {"question": question, "model": model, "best_score": gate.get("best_score"),
            "retrieved_ids": [c["id"] for c in chunks], "raw": "", "llm_ms": 0.0, "removed_citations": []}

    if use_gate and gate.get("refuse"):
        return {**base, "answer": config.REFUSAL_TEXT, "short_answer": "", "refused": True,
                "refused_by": "gate", "cited_ids": []}

    t0 = time.perf_counter()
    raw = api_client.chat(build_messages(question, chunks), model=model, max_tokens=config.LLM_MAX_TOKENS)
    llm_ms = 1000 * (time.perf_counter() - t0)
    first = next((ln for ln in raw.splitlines() if ln.strip()), "")
    if is_refusal(first):
        return {**base, "raw": raw, "llm_ms": llm_ms, "answer": config.REFUSAL_TEXT, "short_answer": "",
                "refused": True, "refused_by": "llm", "cited_ids": []}

    cleaned, valid_ids, removed = check_citations(first, chunks)
    short = extract_short_answer(cleaned)
    if not short:  # only a citation, no answer text
        return {**base, "raw": raw, "llm_ms": llm_ms, "answer": config.REFUSAL_TEXT, "short_answer": "",
                "refused": True, "refused_by": "llm", "cited_ids": [], "removed_citations": removed}
    shown = re.sub(r"^\s*(?:output|answer)\s*:\s*", "", cleaned, flags=re.IGNORECASE)
    return {**base, "raw": raw, "llm_ms": llm_ms, "answer": shown, "short_answer": short, "refused": False,
            "refused_by": None, "cited_ids": valid_ids, "removed_citations": removed}
