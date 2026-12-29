"""Day 0 shared metrics. The ONLY place metrics are computed, so every variant is scored the same way.

Retrieval (Person 1 / 2): recall_at_k, mrr, ndcg_at_k, retrieval_report
Answers   (Person 3):     official SQuAD 2.0 EM/F1 (squad_em_f1)
Refusal   (Person 2 / 3): refusal_report
Citations (Person 3):     citation_accuracy
"""
from __future__ import annotations

import collections
import math
import re
import string
from typing import Dict, Iterable, List, Sequence


# ======================================================================= retrieval
def gold_rank(ranked_ids: Sequence[str], gold_id: str) -> int | None:
    """1-based rank of the gold paragraph, or None if it was not retrieved."""
    for i, cid in enumerate(ranked_ids, start=1):
        if cid == gold_id:
            return i
    return None


def recall_at_k(ranks: Iterable[int | None], k: int) -> float:
    ranks = list(ranks)
    return sum(1 for r in ranks if r is not None and r <= k) / len(ranks)


def mrr(ranks: Iterable[int | None]) -> float:
    """Mean reciprocal rank over the retrieved depth (0 when the gold is not retrieved)."""
    ranks = list(ranks)
    return sum(1.0 / r for r in ranks if r is not None) / len(ranks)


def ndcg_at_k(ranks: Iterable[int | None], k: int = 10) -> float:
    """nDCG@k with a single relevant paragraph per question (ideal DCG = 1)."""
    ranks = list(ranks)
    return sum(1.0 / math.log2(r + 1) for r in ranks if r is not None and r <= k) / len(ranks)


def retrieval_report(ranked_ids_per_q: List[Sequence[str]], gold_ids: List[str]) -> Dict[str, float]:
    """Standard retrieval row for the results table. Use answerable questions only."""
    assert len(ranked_ids_per_q) == len(gold_ids)
    ranks = [gold_rank(r, g) for r, g in zip(ranked_ids_per_q, gold_ids)]
    depth = max(len(r) for r in ranked_ids_per_q)
    return {
        "n": len(ranks),
        "R@1": recall_at_k(ranks, 1),
        "R@5": recall_at_k(ranks, 5),
        "R@10": recall_at_k(ranks, 10),
        f"R@{depth}": recall_at_k(ranks, depth),
        f"MRR@{depth}": mrr(ranks),
        "nDCG@10": ndcg_at_k(ranks, 10),
    }


# ======================================================================= SQuAD 2.0 EM / F1
# Logic copied from the official SQuAD v2.0 evaluation script (evaluate-v2.0.py).
def normalize_answer(s: str) -> str:
    """Lower text and remove punctuation, articles and extra whitespace."""
    def remove_articles(text):
        return re.sub(re.compile(r"\b(a|an|the)\b", re.UNICODE), " ", text)

    def white_space_fix(text):
        return " ".join(text.split())

    def remove_punc(text):
        exclude = set(string.punctuation)
        return "".join(ch for ch in text if ch not in exclude)

    return white_space_fix(remove_articles(remove_punc(s.lower())))


def _get_tokens(s: str) -> List[str]:
    return normalize_answer(s).split() if s else []


def compute_exact(a_gold: str, a_pred: str) -> int:
    return int(normalize_answer(a_gold) == normalize_answer(a_pred))


def compute_f1(a_gold: str, a_pred: str) -> float:
    gold_toks, pred_toks = _get_tokens(a_gold), _get_tokens(a_pred)
    common = collections.Counter(gold_toks) & collections.Counter(pred_toks)
    num_same = sum(common.values())
    if len(gold_toks) == 0 or len(pred_toks) == 0:
        # If either is no-answer, F1 is 1 if they agree, 0 otherwise
        return float(gold_toks == pred_toks)
    if num_same == 0:
        return 0.0
    precision = num_same / len(pred_toks)
    recall = num_same / len(gold_toks)
    return 2 * precision * recall / (precision + recall)


def squad_em_f1(questions: List[dict], predictions: Dict[str, str]) -> Dict[str, float]:
    """Official-style SQuAD 2.0 scores.

    questions:   Question dicts (schema.Question)
    predictions: qid -> answer text. A refusal MUST be passed as "" (empty string), and
                 citations must already be stripped (see strip_citations).
    Returns overall / HasAns / NoAns EM and F1 in percent.
    """
    em, f1, has, no = {}, {}, [], []
    for q in questions:
        golds = [a for a in q["gold_answers"] if normalize_answer(a)] or [""]
        pred = predictions.get(q["qid"], "")
        em[q["qid"]] = max(compute_exact(g, pred) for g in golds)
        f1[q["qid"]] = max(compute_f1(g, pred) for g in golds)
        (has if q["is_answerable"] else no).append(q["qid"])

    def avg(d, ids):
        return 100.0 * sum(d[i] for i in ids) / len(ids) if ids else float("nan")

    ids = [q["qid"] for q in questions]
    return {
        "exact": avg(em, ids), "f1": avg(f1, ids), "total": len(ids),
        "HasAns_exact": avg(em, has), "HasAns_f1": avg(f1, has), "HasAns_total": len(has),
        "NoAns_exact": avg(em, no), "NoAns_f1": avg(f1, no), "NoAns_total": len(no),
    }


_CITATION_RE = re.compile(r"\[[^\[\]]+?,\s*(?:paragraph|para|slide)\s*\d+\]", re.IGNORECASE)


def strip_citations(answer: str) -> str:
    """Remove [Title, paragraph N] tags before EM/F1 scoring."""
    return " ".join(_CITATION_RE.sub(" ", answer).split())


# ======================================================================= refusal
def refusal_report(is_answerable: List[bool], refused: List[bool]) -> Dict[str, float]:
    """Positive class = "refuse". Correct refusal = refusing an unanswerable question."""
    assert len(is_answerable) == len(refused)
    tp = sum(1 for a, r in zip(is_answerable, refused) if not a and r)
    fp = sum(1 for a, r in zip(is_answerable, refused) if a and r)
    fn = sum(1 for a, r in zip(is_answerable, refused) if not a and not r)
    n_ans = sum(is_answerable)
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return {
        "refusal_precision": p,
        "refusal_recall": r,
        "refusal_f1": 2 * p * r / (p + r) if p + r else 0.0,
        "false_refusal_rate": fp / n_ans if n_ans else 0.0,
        "n_answerable": n_ans,
        "n_unanswerable": len(is_answerable) - n_ans,
    }


# ======================================================================= citations
def citation_accuracy(cited_ids_per_q: List[List[str]], gold_ids: List[str]) -> Dict[str, float]:
    """For answerable questions.

    strict:   share of ALL answerable questions whose (validated) citations include the gold paragraph
    answered: same, but only over questions that were answered with at least one citation
    """
    hits = [g in set(c) for c, g in zip(cited_ids_per_q, gold_ids)]
    answered = [h for c, h in zip(cited_ids_per_q, hits) if c]
    return {
        "citation_acc_strict": sum(hits) / len(hits) if hits else 0.0,
        "citation_acc_answered": sum(answered) / len(answered) if answered else 0.0,
        "n_with_citation": len(answered),
    }
