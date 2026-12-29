import os

# count whitespace-separated words within each section
CHUNK_SIZE = 400
CHUNK_NAME = "chunks.jsonl"
if "FAR_CHUNK_SIZE" in os.environ:
    CHUNK_SIZE = int(os.environ["FAR_CHUNK_SIZE"])
    CHUNK_NAME = f"chunks-{CHUNK_SIZE}.jsonl"
CHUNK_OVERLAP = 50

# local embedding settings
OLLAMA_URL = "http://127.0.0.1:11434"
EMBED_MODEL = "nomic-embed-text:v1.5"
BATCH_SIZE = 16

# retrieval defaults
TOP_K = 5
HYBRID_DEPTH = 50
RRF_K = 60

# answer generation
MODE = "local"
LLM_MODEL = "qwen3:4b-instruct"
CONTEXT_SIZE = 8192
ABSTAIN = "I can't find this in the FAR/DFARS"

# starting values for the optional retrieval check
USE_ABSTAIN_RULE = True
MIN_COSINE = 0.65
MIN_TERM_COVERAGE = 0.60

# evaluation only; hosted judging must be enabled explicitly
JUDGE_PROVIDER = "local"
JUDGE_MODEL = LLM_MODEL

# Streamlit demo
DEMO_MODEL = "gpt-6-luna"
DAILY_LIMIT = 100
USE_MINILM_LOCALLY = False
