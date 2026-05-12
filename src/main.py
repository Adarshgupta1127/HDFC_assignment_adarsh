from src.config import PIPELINE_OUTPUT_JSON, RAG_OUTPUT_JSON, TRANSCRIPT_JSON
from src.ingest import ingest_faq
from src.rag import answer_query
from src.transcribe import transcribe_audio
from src.utils.io_helpers import write_json


def run_pipeline() -> None:
    transcript_payload = transcribe_audio()
    write_json(TRANSCRIPT_JSON, transcript_payload)

    ingest_info = ingest_faq()

    query = transcript_payload.get("transcript", "").strip()
    if not query:
        raise ValueError("Transcript is empty. Cannot run RAG query.")

    rag_payload = answer_query(query)
    write_json(RAG_OUTPUT_JSON, rag_payload)

    final_payload = {
        "transcript": transcript_payload,
        "ingest": ingest_info,
        "rag": rag_payload,
    }
    write_json(PIPELINE_OUTPUT_JSON, final_payload)

    print(f"Saved transcript: {TRANSCRIPT_JSON}")
    print(f"Saved rag answer: {RAG_OUTPUT_JSON}")
    print(f"Saved full output: {PIPELINE_OUTPUT_JSON}")


if __name__ == "__main__":
    run_pipeline()
