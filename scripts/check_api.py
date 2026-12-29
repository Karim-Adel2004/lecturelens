"""Run this first (anyone on the team) to confirm the API works for all three parts.

    python scripts/check_api.py

Checks: key found -> /models -> /embeddings (Person 1) -> /rerank (Person 2) -> /chat/completions (Person 3).
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import api_client, config  # noqa: E402


def check(name, fn):
    t0 = time.perf_counter()
    try:
        out = fn()
        print(f"[ OK ] {name:<34} {time.perf_counter() - t0:5.1f}s  {out}")
        return True
    except Exception as e:  # noqa: BLE001
        print(f"[FAIL] {name:<34} {type(e).__name__}: {str(e)[:300]}")
        return False


def main() -> None:
    print(f"API base: {config.API_BASE_URL}")
    ok = check("API key", lambda: f"{config.API_KEY_ENV} found ({len(api_client.get_api_key())} chars)")
    if not ok:
        sys.exit(1)

    def models():
        ids = api_client.list_models()
        want = [config.EMBED_MODEL, config.RERANKER_MODEL, config.LLM_MODEL]
        missing = [m for m in want if m not in ids]
        return f"{len(ids)} models" + (f"; MISSING: {missing}" if missing else "; embed/rerank/LLM all listed")

    check("GET /models", models)
    check(f"POST /embeddings ({config.EMBED_MODEL})",
          lambda: f"dim={api_client.embed(['The Normans conquered England in 1066.'], use_cache=False).shape[1]}")
    def rr():
        s = api_client.rerank("When did the Normans conquer England?",
                              ["The Normans conquered England in 1066.", "Photosynthesis converts light into energy."])
        verdict = "relevant doc ranked first" if s[0] > s[1] else "WARNING: wrong order"
        return f"mode={api_client.rerank_mode()} scores={[round(x, 3) for x in s]} ({verdict})"

    check(f"rerank ({config.RERANKER_MODEL})", rr)
    check(f"POST /chat/completions ({config.LLM_MODEL})",
          lambda: repr(api_client.chat([{"role": "user", "content": "Reply with exactly: OK"}])[:60]))
    if config.JUDGE_MODEL != config.LLM_MODEL:
        check(f"POST /chat/completions ({config.JUDGE_MODEL}, judge)",
              lambda: repr(api_client.chat([{"role": "user", "content": "Reply with exactly: OK"}],
                                           model=config.JUDGE_MODEL)[:60]))
    print("\nrerank tries /rerank, then /score, then the Qwen3-Reranker yes/no prompt through chat. "
          "Force one with LECTURELENS_RERANK_MODE=rerank|score|chat.")


if __name__ == "__main__":
    main()
