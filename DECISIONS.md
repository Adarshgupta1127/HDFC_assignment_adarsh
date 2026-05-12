# DECISIONS

## 1) Model Selection

- **ASR**: `faster-whisper` with `base` model.
  - Reason: good balance of speed and accuracy on laptop CPU.
- **Embedding**: `sentence-transformers/all-MiniLM-L6-v2`.
  - Reason: small, fast, strong baseline for FAQ retrieval.
- **LLM**: `llama3.1:8b` via Ollama.
  - Reason: reliable local instruction-following and grounding with short prompts.

## 2) Chunking Strategy

- Used `RecursiveCharacterTextSplitter` with:
  - `chunk_size=700`
  - `chunk_overlap=120`
- Why: FAQ answers are usually short-to-medium. This keeps enough context in one chunk while overlap reduces boundary loss.

## 3) Tradeoffs for Simplicity/Speed

- Single collection and direct re-ingest each run (easy to explain, not fastest).
- Simple FAQ-number extraction by regex; may miss unusual formatting.
- Prompt-based grounding only (no advanced reranker or citation parser).

## 4) Production Readiness Improvements

- Add async pipeline + queue for high traffic.
- Add reranking (e.g., cross-encoder) for better retrieval precision.
- Add automatic evaluation set and regression tests.
- Add structured logging, metrics, retries, and health checks.
- Add stricter source-citation extraction and answer guardrails.
- Persist ingest cache by PDF hash (skip re-indexing unchanged files).

## 5) Fallback Note

- Primary path is fully local. If local inference is not possible on a machine, fallback can be Groq free tier with open-source Llama/Mistral only (as per assignment), and this should be documented at runtime.
