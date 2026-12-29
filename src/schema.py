"""Day 0 shared data contracts.

These formats and function signatures are fixed. Do not rename keys without telling the team.

Chunk           {id, title, para_idx, text}
Question        {qid, question, is_answerable, gold_answers, gold_para_id}
RetrievedChunk  {chunk, score, rank}

retrieve_hybrid(question: str, k: int = 20) -> list[RetrievedChunk]          # Person 1
retrieve_and_gate(question: str) -> GateResult                               # Person 2
    GateResult = {chunks: list[RetrievedChunk] (top 5), best_score: float, refuse: bool}
"""
from __future__ import annotations

from typing import List, TypedDict


class Chunk(TypedDict):
    id: str          # "<split>::<title>::<para_idx>", e.g. "dev::Normans::3"
    title: str       # Wikipedia article title  (= "Lecture" in LectureLens)
    para_idx: int    # paragraph index inside the article (= "slide number")
    text: str


class Question(TypedDict):
    qid: str
    question: str
    is_answerable: bool
    gold_answers: List[str]   # unique gold answer texts; [] for unanswerable
    gold_para_id: str         # paragraph the question was written on (also set for unanswerable)


class RetrievedChunk(TypedDict):
    chunk: Chunk
    score: float     # retriever-specific score (BM25, cosine, RRF or reranker)
    rank: int        # 1-based


class GateResult(TypedDict):
    chunks: List[RetrievedChunk]
    best_score: float
    refuse: bool


CHUNK_KEYS = {"id", "title", "para_idx", "text"}
QUESTION_KEYS = {"qid", "question", "is_answerable", "gold_answers", "gold_para_id"}


def make_chunk_id(split: str, title: str, para_idx: int) -> str:
    return f"{split}::{title}::{para_idx}"


def citation(chunk: Chunk) -> str:
    """Citation string used in answers: [Article title, paragraph N]."""
    return f"[{chunk['title']}, paragraph {chunk['para_idx']}]"


def validate_chunks(chunks: list) -> None:
    ids = set()
    for c in chunks:
        assert set(c) == CHUNK_KEYS, f"bad chunk keys: {set(c)}"
        assert isinstance(c["para_idx"], int) and c["text"].strip()
        assert c["id"] not in ids, f"duplicate chunk id {c['id']}"
        ids.add(c["id"])


def validate_question_sets(sets: dict, chunk_ids: set) -> None:
    for name, qs in sets.items():
        if name == "meta":
            continue
        for q in qs:
            assert set(q) == QUESTION_KEYS, f"{name}: bad question keys {set(q)}"
            assert q["gold_para_id"] in chunk_ids, f"{name}: unknown gold para {q['gold_para_id']}"
            assert q["is_answerable"] == bool(q["gold_answers"]), f"{name}: answer/label mismatch {q['qid']}"
