"""Person 1 - steps 1-3: load SQuAD 2.0, chunk paragraphs, build fixed question sets.

Loading order (no Hugging Face needed):
  1. Local raw JSON in data/raw/ (dev-v2.0.json / train-v2.0.json) if present
  2. Official SQuAD 2.0 JSON from GitHub (saved to data/raw/)
  3. Hugging Face datasets (rajpurkar/squad_v2), only if GitHub is unreachable
All give identical records; ids and order are the same.
"""
from __future__ import annotations

import json
import random
import urllib.request
from typing import Dict, List

from . import config
from .schema import Chunk, Question, make_chunk_id

RAW_NAMES = {"validation": "dev-v2.0.json", "train": "train-v2.0.json"}


# ----------------------------------------------------------------------------- loading
def _records_from_raw_json(obj: dict) -> List[dict]:
    recs = []
    for art in obj["data"]:
        for p in art["paragraphs"]:
            for qa in p["qas"]:
                recs.append({
                    "id": qa["id"], "title": art["title"], "context": p["context"],
                    "question": qa["question"],
                    "answers": [a["text"] for a in qa.get("answers", [])],
                })
    return recs


def load_squad_split(split: str = "validation") -> List[dict]:
    """Return flat records: {id, title, context, question, answers: [text, ...]}."""
    local = config.RAW_DIR / RAW_NAMES[split]
    if local.exists():
        with open(local, encoding="utf-8") as f:
            return _records_from_raw_json(json.load(f))
    try:
        config.RAW_DIR.mkdir(parents=True, exist_ok=True)
        print(f"[data] downloading {RAW_NAMES[split]} from GitHub")
        urllib.request.urlretrieve(config.RAW_URLS[split], local)
        with open(local, encoding="utf-8") as f:
            return _records_from_raw_json(json.load(f))
    except Exception as e:
        print(f"[data] GitHub download failed ({type(e).__name__}); trying Hugging Face datasets")
        from datasets import load_dataset
        ds = load_dataset(config.HF_DATASET, split=split)
        return [{"id": r["id"], "title": r["title"], "context": r["context"],
                 "question": r["question"], "answers": list(r["answers"]["text"])} for r in ds]


# ----------------------------------------------------------------------------- chunking
def build_chunks(records: List[dict], split_tag: str) -> tuple[List[Chunk], Dict[tuple, str]]:
    """One unique paragraph = one chunk.

    para_idx = 0-based position of the paragraph inside its article (same as the
    paragraph order in the official SQuAD JSON).
    Returns (chunks, map (title, context) -> chunk id).
    """
    chunks: List[Chunk] = []
    key_to_id: Dict[tuple, str] = {}
    next_idx: Dict[str, int] = {}
    for r in records:
        key = (r["title"], r["context"])
        if key in key_to_id:
            continue
        idx = next_idx.get(r["title"], 0)
        next_idx[r["title"]] = idx + 1
        cid = make_chunk_id(split_tag, r["title"], idx)
        key_to_id[key] = cid
        chunks.append({"id": cid, "title": r["title"], "para_idx": idx, "text": r["context"]})
    return chunks, key_to_id


# ----------------------------------------------------------------------------- questions
def build_questions(records: List[dict], key_to_id: Dict[tuple, str]) -> List[Question]:
    out: List[Question] = []
    for r in records:
        golds = list(dict.fromkeys(a for a in r["answers"] if a.strip()))  # unique, keep order
        out.append({
            "qid": r["id"],
            "question": r["question"].strip(),
            "is_answerable": bool(golds),
            "gold_answers": golds,
            "gold_para_id": key_to_id[(r["title"], r["context"])],
        })
    return out


def build_question_sets(questions: List[Question], seed: int = config.SEED) -> dict:
    """Fixed, reproducible, disjoint tuning/test sets; llm_subset from test; faithfulness from llm_subset."""
    rng = random.Random(seed)
    ans = sorted((q for q in questions if q["is_answerable"]), key=lambda q: q["qid"])
    una = sorted((q for q in questions if not q["is_answerable"]), key=lambda q: q["qid"])
    rng.shuffle(ans)
    rng.shuffle(una)

    ta, tu = config.SET_SIZES["tuning"]
    sa, su = config.SET_SIZES["test"]
    la, lu = config.SET_SIZES["llm_subset"]
    tuning = ans[:ta] + una[:tu]
    test_ans, test_una = ans[ta:ta + sa], una[tu:tu + su]
    test = test_ans + test_una
    llm = rng.sample(test_ans, la) + rng.sample(test_una, lu)
    faith = rng.sample(llm, config.FAITHFULNESS_SIZE)
    for s in (tuning, test, llm):
        rng.shuffle(s)

    assert not {q["qid"] for q in tuning} & {q["qid"] for q in test}, "tuning/test overlap"
    return {
        "meta": {
            "seed": seed,
            "source": "SQuAD 2.0 dev (rajpurkar/squad_v2, split=validation)",
            "sizes": {"tuning": len(tuning), "test": len(test),
                      "llm_subset": len(llm), "faithfulness": len(faith)},
            "notes": "tuning and test are disjoint; llm_subset is drawn from test; "
                     "faithfulness is drawn from llm_subset. gold_para_id is also set for "
                     "unanswerable questions (the paragraph the question was written on).",
        },
        "tuning": tuning,
        "test": test,
        "llm_subset": llm,
        "faithfulness": faith,
    }
