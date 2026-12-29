# LectureLens: Hybrid-Search RAG with Reranking and Grounded Refusal

LectureLens answers questions from a fixed set of documents, cites the paragraphs it used, and refuses when the documents do not cover the question.

Every model runs through one OpenAI-compatible API, so no GPU and no Hugging Face downloads are needed.

## Team

| Name | ID | Role |
|---|---|---|
| Alhassan Fedawy | 231004949 | Data and retrieval |
| Karim Adel | 221006063 | Reranker and refusal gate |
| Roaa Ahmed | 221005006 | Generation, answer metrics and demo |

## Quick start (any laptop)

```
pip install -r requirements.txt
copy .env.example .env          (Windows; on Linux/macOS: cp .env.example .env)
   -> open .env, paste your API key and your API address (LECTURELENS_API_BASE)
python scripts/check_api.py     (optional: confirms the API key and models work)
python app.py                   (demo on http://127.0.0.1:7860)
```

The search indexes and the refusal threshold are included, so nothing has to be built first.

## API setup

The models come from any OpenAI-compatible API that serves the models below. Set its address in `.env` as `LECTURELENS_API_BASE`. These endpoints are used:
- `/chat/completions`
- `/embeddings`
- `/models`

The key is read from `LECTURELENS_API_KEY` (or `OPENAI_API_KEY`), from the environment or from `.env`. It is never written in code. `.env` is git-ignored.

| Role | Default (`src/config.py`) | Swap with |
|---|---|---|
| Dense embeddings | `bge-m3` | `LECTURELENS_EMBED_MODEL` (needs a matching index in `data/indexes/`) |
| Reranker | `qwen3-reranker-0.6b` | `LECTURELENS_RERANK_MODEL` (the refusal threshold must be tuned again) |
| Generator LLM | `qwen-3.8-27b` | `LECTURELENS_LLM_MODEL`, or the box in the demo |

**Reranking.** APIs offer reranking in different ways. If no mode is set, `api_client.rerank()` tries these in order and remembers the first that works:
1. `/rerank` (vLLM, Jina and Cohere format)
2. `/score` (vLLM score API)
3. The official Qwen3-Reranker yes/no prompt through `/chat/completions`. The score is P(yes) / (P(yes) + P(no)) from logprobs.

A fourth mode, `rerank_qwen`, calls `/rerank` with the Qwen3-Reranker chat template. It is only used when set explicitly, and it is the mode this project runs with. Scores differ between modes, so use it with the included threshold.

`check_api.py` prints which mode is used. Mode 3 makes 20 calls per question (8 in parallel) instead of 1, and every score is cached. To force a mode, set `LECTURELENS_RERANK_MODE=rerank|rerank_qwen|score|chat`.

## Folder layout

```
lecturelens/
├── app.py                 Gradio demo
├── src/
│   ├── config.py          all paths, seeds, model names, constants
│   ├── schema.py          data formats + validators
│   ├── api_client.py      model API: embed / rerank / chat, retries, caching, thread-safe
│   ├── io_utils.py        reading and writing files
│   ├── data.py            load SQuAD 2.0, chunk
│   ├── retrieval.py       BM25, dense + FAISS, RRF, retrieve_hybrid
│   ├── rerank.py          reranking (cached)
│   ├── gate.py            retrieve_and_gate
│   ├── generation.py      grounded prompt, LLM wrapper, answer extraction, refusal detection
│   ├── citations.py       citation checker
│   └── metrics.py         text helpers used by generation.py, and metric functions
├── scripts/check_api.py   checks the API key and models
├── data/                  chunks.json (1,204), chunks_dev_train.json (20,233), question_sets.json, indexes/
└── results/gate_threshold.json   the refusal threshold for each knowledge base
```

## Data formats

| Object | Format |
|---|---|
| Chunk | `{id, title, para_idx, text}`; `id = "dev::<title>::<para_idx>"` |
| Question | `{qid, question, is_answerable, gold_answers, gold_para_id}` |
| RetrievedChunk | `{chunk, score, rank}` (rank is 1-based) |
| `retrieve_hybrid(question, k=20)` | `-> list[RetrievedChunk]` |
| `retrieve_and_gate(question)` | `-> {chunks: top-5 RetrievedChunk, best_score, refuse}` |
| `generate_answer(question, gate)` | `-> {answer, short_answer, refused, refused_by, cited_ids, ...}` |
| Citation | `[<title>, paragraph <para_idx>]` |
| Refusal text | `"This is not covered in the lectures."` |

## Data and retrieval

- **Data:** SQuAD 2.0 dev.
  - One unique paragraph = one chunk: 1,204 paragraphs from 35 articles.
  - `para_idx` is the 0-based position inside the article.
  - The second knowledge base adds 19,029 train paragraphs as distractors.
- **BM25:** `rank_bm25` Okapi (k1 = 1.5, b = 0.75), stored as a sparse matrix. Scores are identical to `rank_bm25`.
- **Dense:** API embeddings with the per-model query prefix, L2-normalized, searched with FAISS `IndexFlatIP` (exact cosine).
- **Hybrid:** RRF (k = 60) over the top 100 of each retriever; returns the top 20.

## Reranker and refusal gate

1. Reranks the hybrid top 20 for the question and keeps the top 5. Scores are cached.
2. Refuses if the best score is below the threshold, without calling the LLM.

The threshold is stored per knowledge base in `results/gate_threshold.json`. It was tuned on a separate tuning set, with false refusals kept at 10% or below.

## Generation and demo

- **Grounded prompt** (`generation.py`):
  - Answer only from the context.
  - Give the shortest exact answer span plus `[Title, paragraph N]`.
  - Otherwise reply exactly with the refusal text.
  - Includes two short examples: one answer, one refusal.
  - Temperature 0. `<think>` blocks from reasoning models are removed.
- **Citation checker** (`citations.py`):
  - Parses every citation, including several per bracket and titles that contain commas.
  - Keeps only citations that point to a retrieved chunk and removes the rest.
- **Demo** (`app.py`):
  - Question box, knowledge-base choice, gate on/off, and the LLM name.
  - Shows the answer with citations, or the refusal and which stage refused.
  - Shows the best score vs the threshold, the timings, and the top-5 passages with the cited ones marked.
