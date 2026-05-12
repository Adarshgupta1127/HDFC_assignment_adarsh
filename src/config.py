from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
INPUT_DIR = ROOT_DIR / "input"
DATA_DIR = ROOT_DIR / "data"
OUTPUT_DIR = ROOT_DIR / "output"

AUDIO_FILE = INPUT_DIR / "investor_sample.mp3"
FAQ_FILE = INPUT_DIR / "SunriseAMC_FAQ.pdf"

TRANSCRIPT_JSON = OUTPUT_DIR / "transcript.json"
RAG_OUTPUT_JSON = OUTPUT_DIR / "rag_answer.json"
PIPELINE_OUTPUT_JSON = OUTPUT_DIR / "pipeline_output.json"

CHROMA_DIR = DATA_DIR / "chroma_db"
COLLECTION_NAME = "sunrise_faq"

WHISPER_MODEL = "base"
WHISPER_DEVICE = "cpu"
WHISPER_COMPUTE_TYPE = "int8"

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
OLLAMA_MODEL = "llama3.1:8b"
OLLAMA_URL = "http://localhost:11434/api/generate"

CHUNK_SIZE = 700
CHUNK_OVERLAP = 120
TOP_K = 3
