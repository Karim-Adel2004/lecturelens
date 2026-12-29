"""Person 3 - task 2: citation checker.

The LLM must cite as [Title, paragraph N]. check_citations() finds every citation in the answer,
keeps the ones that point to one of the retrieved chunks, and removes the rest (fake, mistyped or
pointing to a chunk that was not retrieved).

    clean_answer, valid_ids, removed = check_citations(answer, retrieved_chunks)
"""
from __future__ import annotations

import re
from typing import Dict, List, Sequence, Tuple

from .schema import Chunk

# one bracket may hold several citations separated by ';'  e.g. [Normans, paragraph 3; Normans, paragraph 4]
_BRACKET_RE = re.compile(r"\[([^\[\]]*?(?:paragraph|para|slide|p\.)\s*\d+[^\[\]]*?)\]", re.IGNORECASE)
_ONE_RE = re.compile(r"^\s*(.+?)\s*,\s*(?:paragraph|para|slide|p\.)\s*(\d+)\s*$", re.IGNORECASE)


def _norm_title(t: str) -> str:
    return re.sub(r"[\s_]+", " ", t).strip().strip('"\'').lower()


def parse_citations(text: str) -> List[Tuple[str, int, str]]:
    """[(title, para_idx, raw_bracket_text), ...] in order of appearance."""
    out = []
    for m in _BRACKET_RE.finditer(text):
        for part in m.group(1).split(";"):
            one = _ONE_RE.match(part)
            if one:
                out.append((one.group(1), int(one.group(2)), m.group(0)))
    return out


def check_citations(answer: str, chunks: Sequence[Chunk]) -> Tuple[str, List[str], List[str]]:
    """Returns (answer with invalid citations removed, valid chunk ids (unique, in order), removed citations)."""
    lookup: Dict[Tuple[str, int], str] = {(_norm_title(c["title"]), c["para_idx"]): c["id"] for c in chunks}
    valid: List[str] = []
    removed: List[str] = []

    def fix(m: re.Match) -> str:
        kept = []
        for part in m.group(1).split(";"):
            one = _ONE_RE.match(part)
            cid = lookup.get((_norm_title(one.group(1)), int(one.group(2)))) if one else None
            if cid:
                kept.append(part.strip())
                if cid not in valid:
                    valid.append(cid)
            else:
                removed.append(part.strip())
        return f"[{'; '.join(kept)}]" if kept else ""

    cleaned = _BRACKET_RE.sub(fix, answer)
    cleaned = re.sub(r"[ \t]+([.,;:])", r"\1", re.sub(r"[ \t]{2,}", " ", cleaned)).strip()
    return cleaned, valid, removed
