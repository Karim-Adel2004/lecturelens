"""Day 0 shared configuration. Every team member imports constants from here.

Change a value here (never hard-code it in a notebook) so all three parts stay in sync.
"""
import os
from pathlib import Path

# ---------------------------------------------------------------- paths
ROOT = Path(__file__).resolve().parent.parent


def load_dotenv(path: "Path | None" = None) -> None:
    """Read KEY=value lines from .env into os.environ. Runs at import, BEFORE any setting below is
    read, so every LECTURELENS_* override in .env takes effect. A variable already set in the shell
    wins over .env. Text after ' #' is a comment."""
    path = path or (ROOT / ".env")   # ROOT read at call time (tests point it at a temp folder)
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        v = v.split(" #", 1)[0].split("\t#", 1)[0].strip().strip('"').strip("'")
        os.environ.setdefault(k.strip(), v)


load_dotenv()
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"            # optional local copies of dev-v2.0.json / train-v2.0.json
INDEX_DIR = DATA_DIR / "indexes"
RESULTS_DIR = ROOT / "results"
RUNS_DIR = RESULTS_DIR / "runs"

CHUNKS_FILE = DATA_DIR / "chunks.json"                  # dev-only knowledge base (main setting)
CHUNKS_LARGE_FILE = DATA_DIR / "chunks_dev_train.json"  # dev + train distractors (scale setting)
QUESTION_SETS_FILE = DATA_DIR / "question_sets.json"

# Knowledge-base names -> chunk file
KB_FILES = {"dev": CHUNKS_FILE, "dev_train": CHUNKS_LARGE_FILE}

# ---------------------------------------------------------------- dataset
HF_DATASET = "rajpurkar/squad_v2"
RAW_URLS = {
    "train": "https://raw.githubusercontent.com/rajpurkar/SQuAD-explorer/master/dataset/train-v2.0.json",
    "validation": "https://raw.githubusercontent.com/rajpurkar/SQuAD-explorer/master/dataset/dev-v2.0.json",
}

# ---------------------------------------------------------------- question sets
SEED = 42
SET_SIZES = {
    # name: (answerable, unanswerable)
    "tuning": (250, 250),
    "test": (500, 500),
    "llm_subset": (150, 150),  # drawn from test
}
FAITHFULNESS_SIZE = 50         # drawn from llm_subset

# ---------------------------------------------------------------- retrieval
BM25_K1 = 1.5
BM25_B = 0.75
RRF_K = 60
FUSION_DEPTH = 100   # how many results each retriever contributes to RRF
DEFAULT_K = 20       # retrieve_hybrid default (reranker re-scores these 20)

# ---------------------------------------------------------------- model API (all three people)
# OpenAI-compatible endpoint. The key is NEVER written in code: set it as an environment variable
#   Windows (cmd):        set LECTURELENS_API_KEY=your-key
#   Windows (PowerShell): $env:LECTURELENS_API_KEY="your-key"
#   Linux / macOS:        export LECTURELENS_API_KEY=your-key
# or put it in a .env file in the project root (see .env.example; .env is git-ignored).
# OPENAI_API_KEY is also accepted (same variable the official openai client uses).
API_BASE_URL = os.environ.get("LECTURELENS_API_BASE", "")   # required: set it in .env
API_KEY_ENV = "LECTURELENS_API_KEY"
API_TIMEOUT_S = 120
API_MAX_RETRIES = 6

# Dense retrieval (Person 1). Switch model here or with --embed-model; each model gets its own index files.
EMBED_MODEL = os.environ.get("LECTURELENS_EMBED_MODEL", "bge-m3")
EMBED_BATCH_SIZE = 32
# Query-side instruction per model (passages are always embedded as-is).
EMBED_QUERY_PREFIX = {
    "bge-m3": "",  # bge-m3 dense retrieval needs no instruction
    "qwen3-embedding-0.6b": "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery: ",
    "qwen3-embedding-8b": "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery: ",
}

# ---------------------------------------------------------------- reranker / gate (Person 2)
RERANKER_MODEL = os.environ.get("LECTURELENS_RERANK_MODEL", "qwen3-reranker-0.6b")
RERANK_KEEP = 5

# ---------------------------------------------------------------- generation (Person 3)
# Any chat model on the API works; change here, with LECTURELENS_LLM_MODEL, or with --llm.
LLM_MODEL = os.environ.get("LECTURELENS_LLM_MODEL", "qwen-3.8-27b")
LLM_MAX_TOKENS = 1024          # room for reasoning models; answers themselves are short
LLM_WORKERS = 4                # parallel LLM calls (lower it if you hit rate limits)
REFUSAL_TEXT = "This is not covered in the lectures."
# Judge for the RAGAS-style faithfulness check (a different, larger model than the generator)
JUDGE_MODEL = os.environ.get("LECTURELENS_JUDGE_MODEL", "gpt-oss-120b")