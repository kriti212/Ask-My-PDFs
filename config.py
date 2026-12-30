"""All settings for the RAG pipeline in one place."""
from pathlib import Path

ROOT = Path(__file__).parent
INDEX_DIR = ROOT / "index"
DEFAULT_PDF = ROOT / "GATE2027-IB.pdf"

# Models
EMBED_MODEL = "BAAI/bge-small-en-v1.5"
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
LLM_MODEL = "gemma4:e2b"

# BGE models expect this instruction on questions only, never on chunks.
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

# Chunking (measured in embedding-model tokens; the model's limit is 512)
CHUNK_TOKENS = 350
OVERLAP_TOKENS = 50

# Retrieval
SEARCH_K = 20       # results taken from each of FAISS and BM25
RERANK_K = 15       # merged candidates passed to the re-ranker
TOP_K = 3           # chunks sent to the LLM
RRF_CONSTANT = 60   # standard Reciprocal Rank Fusion constant

# Generation
NUM_CTX = 8096    # room for 3 chunks + prompt + answer; larger uses more RAM
MAX_ANSWER_TOKENS = 800
TEMPERATURE = 0.1
KEEP_ALIVE = "30m"  # keep the model in memory between questions

# Increase this when extraction or chunking changes, so old indexes are rebuilt.
INDEX_VERSION = 3   # 3: chunks record every page they cover (page-break citations)

# RAGAS evaluation (ragas_eval.py). The judge runs locally in Ollama; no API key is needed.
JUDGE_MODEL = LLM_MODEL                        # the model that grades the answers
JUDGE_URL = "http://localhost:11434/v1"        # Ollama's OpenAI-compatible address
JUDGE_TEMPERATURE = 0
JUDGE_REASONING = "none"                       # skip thinking: about 30x faster per call
EVAL_EMBED_MODEL = EMBED_MODEL                 # local embeddings for answer correctness
EVAL_MAX_WORKERS = 1                           # Ollama answers one request at a time anyway
EVAL_TIMEOUT = 300                             # seconds per judge request
EVAL_RETRIES = 1                          # retries per request after a connection error
EVAL_RUNS_DIR = ROOT / "eval_runs"


# ---------- validation ----------

MODEL_MAX_TOKENS = 512      # input limit of the embedding model and the re-ranker
HEADER_ALLOWANCE = 100      # the section header added to a chunk can go past CHUNK_TOKENS
APPROVED_CONFIG = ROOT / "evaluation" / "results" / "final" / "final_config.yaml"


def validate() -> list[str]:
    """Problems that would break or silently degrade the pipeline; empty when all is well."""
    errors = []
    positive = {"CHUNK_TOKENS": CHUNK_TOKENS, "SEARCH_K": SEARCH_K, "RERANK_K": RERANK_K, "TOP_K": TOP_K,
                "RRF_CONSTANT": RRF_CONSTANT, "NUM_CTX": NUM_CTX, "MAX_ANSWER_TOKENS": MAX_ANSWER_TOKENS,
                "INDEX_VERSION": INDEX_VERSION}
    for name, value in positive.items():
        if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
            errors.append(f"{name} must be a positive whole number (is {value!r})")
    if errors:
        return errors
    if not isinstance(OVERLAP_TOKENS, int) or not 0 <= OVERLAP_TOKENS < CHUNK_TOKENS:
        errors.append(f"OVERLAP_TOKENS must be between 0 and CHUNK_TOKENS - 1 (is {OVERLAP_TOKENS!r})")
    if CHUNK_TOKENS + HEADER_ALLOWANCE > MODEL_MAX_TOKENS:
        errors.append(f"CHUNK_TOKENS {CHUNK_TOKENS} plus a section header can exceed the models' "
                      f"{MODEL_MAX_TOKENS}-token limit; use at most {MODEL_MAX_TOKENS - HEADER_ALLOWANCE}")
    if not TOP_K <= RERANK_K <= 2 * SEARCH_K:
        errors.append(f"need TOP_K <= RERANK_K <= 2 x SEARCH_K (are {TOP_K}, {RERANK_K}, {SEARCH_K})")
    needed = TOP_K * (CHUNK_TOKENS + HEADER_ALLOWANCE) + MAX_ANSWER_TOKENS + 500   # 500: prompt
    if NUM_CTX < needed:
        errors.append(f"NUM_CTX {NUM_CTX} is too small for {TOP_K} chunks and the answer (need ~{needed})")
    if not isinstance(TEMPERATURE, (int, float)) or not 0 <= TEMPERATURE <= 2:
        errors.append(f"TEMPERATURE must be between 0 and 2 (is {TEMPERATURE!r})")
    for name in ("EMBED_MODEL", "RERANK_MODEL", "LLM_MODEL"):
        if not isinstance(globals()[name], str) or not globals()[name].strip():
            errors.append(f"{name} must name a model")
    if not isinstance(QUERY_PREFIX, str):
        errors.append("QUERY_PREFIX must be text")
    return errors


def approved_differences(path: Path = APPROVED_CONFIG) -> list[str] | None:
    """Where these settings differ from the configuration approved by the evaluation.

    None if the approved file is missing. The application reads its settings from this module;
    the approved file is only compared, so that a drift from the evaluated setup is noticed."""
    if not path.exists():
        return None
    import yaml
    approved = yaml.safe_load(path.read_text(encoding="utf-8"))
    expected = {
        "EMBED_MODEL": approved["embedding"]["model"],
        "QUERY_PREFIX": approved["embedding"]["query_prefix"],
        "CHUNK_TOKENS": approved["chunking"]["chunk_tokens"],
        "OVERLAP_TOKENS": approved["chunking"]["overlap_tokens"],
        "INDEX_VERSION": approved["chunking"]["index_version"],
        "SEARCH_K": approved["retrieval"]["dense_candidates"],
        "RRF_CONSTANT": approved["retrieval"]["rrf_k"],
        "RERANK_MODEL": approved["reranker"]["model"],
        "RERANK_K": approved["reranker"]["candidate_depth"],
        "TOP_K": approved["generation"]["top_k"],
        "LLM_MODEL": approved["generation"]["model"],
    }
    differences = [f"{name}: config.py has {globals()[name]!r}, approved {value!r}"
                   for name, value in expected.items() if globals()[name] != value]
    if approved["retrieval"]["bm25_candidates"] != approved["retrieval"]["dense_candidates"]:
        differences.append("approved BM25 and dense candidate counts differ; the code uses SEARCH_K for both")
    if approved["retrieval"]["method"] != "hybrid" or approved["reranker"]["enabled"] is not True:
        differences.append("the approved file asks for a retrieval method or re-ranker setting the code "
                           "does not implement (it always runs hybrid retrieval with re-ranking)")
    return differences
