"""LectureLens demo (Person 3 - task 6).

    python app.py            # opens http://127.0.0.1:7860
    python app.py --share    # temporary public link (only if you are allowed to share it)

Ask a question -> hybrid search (BM25 + embeddings, RRF) -> reranker top 5 -> refusal gate ->
LLM answer with validated [Title, paragraph N] citations. Shows the passages used and the timings.
"""
from __future__ import annotations

import argparse
import html
import time

import gradio as gr

from src import config
from src.gate import get_threshold, retrieve_and_gate
from src.generation import generate_answer
from src.io_utils import load_json
from src.retrieval import DenseIndex
from src.schema import citation

KBS = [kb for kb in ("dev", "dev_train") if DenseIndex.exists(config.INDEX_DIR / kb)
       and (config.RESULTS_DIR / "gate_threshold.json").exists() and kb in load_json(config.RESULTS_DIR / "gate_threshold.json")]


def _examples():
    if not config.QUESTION_SETS_FILE.exists():
        return []
    test = load_json(config.QUESTION_SETS_FILE)["test"]
    ans = [q["question"] for q in test if q["is_answerable"]][:3]
    una = [q["question"] for q in test if not q["is_answerable"]][:3]
    return [[q] for pair in zip(ans, una) for q in pair]


def answer(question: str, kb: str, use_gate: bool, llm: str):
    question = (question or "").strip()
    if not question:
        return "Type a question.", "", ""
    t0 = time.perf_counter()
    gate = retrieve_and_gate(question, kb=kb)
    t1 = time.perf_counter()
    out = generate_answer(question, gate, model=llm, use_gate=use_gate)
    t2 = time.perf_counter()

    thr = get_threshold(kb)
    if out["refused"]:
        who = "the refusal gate (best reranker score below the threshold)" if out["refused_by"] == "gate" \
            else "the LLM (the passages do not contain the answer)"
        ans_md = f"### 🚫 {config.REFUSAL_TEXT}\n\nRefused by {who}."
    else:
        ans_md = f"### {html.escape(out['answer'])}"
        if out["removed_citations"]:
            ans_md += f"\n\nRemoved invalid citations: {', '.join(out['removed_citations'])}"
    info = (f"**Best reranker score:** {gate['best_score']:.3f}  |  **Threshold:** {thr:.3f}  |  "
            f"**Gate:** {'refuse' if gate['refuse'] else 'pass'}{'' if use_gate else ' (gate off)'}\n\n"
            f"**Time:** retrieval + rerank {1000 * (t1 - t0):.0f} ms, LLM {1000 * (t2 - t1):.0f} ms  |  "
            f"**LLM:** `{llm}`  |  **KB:** `{kb}`")

    cited = set(out["cited_ids"])
    rows = []
    for h in gate["chunks"]:
        c = h["chunk"]
        mark = " ✅ cited" if c["id"] in cited else ""
        text = html.escape(c["text"][:600]) + ("..." if len(c["text"]) > 600 else "")
        rows.append(f"**{h['rank']}. {html.escape(citation(c))}**  score {h['score']:.3f}{mark}\n\n> {text}")
    return ans_md, info, "\n\n".join(rows)


def build() -> gr.Blocks:
    with gr.Blocks(title="LectureLens") as demo:
        gr.Markdown("# LectureLens\nHybrid search + reranking + grounded answers with citations. "
                    "Refuses when the documents do not cover the question. Knowledge base: SQuAD 2.0 Wikipedia paragraphs.")
        with gr.Row():
            q = gr.Textbox(label="Question", placeholder="e.g. When did the Normans conquer England?", scale=4)
            btn = gr.Button("Ask", variant="primary", scale=1)
        with gr.Row():
            kb = gr.Dropdown(KBS or ["dev"], value=(KBS or ["dev"])[0], label="Knowledge base")
            llm = gr.Textbox(value=config.LLM_MODEL, label="LLM (any chat model on the API)")
            use_gate = gr.Checkbox(value=True, label="Use refusal gate")
        ans = gr.Markdown()
        info = gr.Markdown()
        gr.Markdown("### Retrieved passages (reranked top 5)")
        passages = gr.Markdown()
        ex = _examples()
        if ex:
            gr.Examples(ex, inputs=[q], label="Examples from the test set (answerable and unanswerable alternate)")
        btn.click(answer, [q, kb, use_gate, llm], [ans, info, passages])
        q.submit(answer, [q, kb, use_gate, llm], [ans, info, passages])
    return demo


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--share", action="store_true")
    ap.add_argument("--port", type=int, default=7860)
    a = ap.parse_args()
    build().launch(share=a.share, server_port=a.port)
