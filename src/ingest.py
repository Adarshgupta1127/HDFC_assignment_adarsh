import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import chromadb
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

from src.config import CHROMA_DIR, CHUNK_OVERLAP, CHUNK_SIZE, COLLECTION_NAME, EMBED_MODEL, FAQ_FILE


@dataclass
class ChunkItem:
    chunk_id: str
    text: str
    faq_question_no: str
    page: int


def extract_pdf_text(pdf_path: Path) -> list[dict[str, Any]]:
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF file not found: {pdf_path}")

    reader = PdfReader(str(pdf_path))
    pages: list[dict[str, Any]] = []

    for i, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if text:
            pages.append({"page": i, "text": text})

    if not pages:
        raise ValueError("No readable text found in PDF.")
    return pages


def find_faq_number(text: str) -> str:
    patterns = [
        r"(?:Q(?:uestion)?\s*[:.-]?\s*)(\d{1,3})",
        r"(?:FAQ\s*[:#-]?\s*)(\d{1,3})",
        r"(?:^|\n)\s*(\d{1,3})[.)-]\s+",
    ]
    for p in patterns:
        m = re.search(p, text, flags=re.IGNORECASE)
        if m:
            return m.group(1)
    return "unknown"


def chunk_pages(pages: list[dict[str, Any]]) -> list[ChunkItem]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    chunks: list[ChunkItem] = []
    idx = 0

    for page in pages:
        page_chunks = splitter.split_text(page["text"])
        page_faq_no = find_faq_number(page["text"])

        for c in page_chunks:
            idx += 1
            chunk_id = f"chunk_{idx}"
            this_faq_no = find_faq_number(c)
            if this_faq_no == "unknown":
                this_faq_no = page_faq_no

            chunks.append(
                ChunkItem(
                    chunk_id=chunk_id,
                    text=c,
                    faq_question_no=this_faq_no,
                    page=page["page"],
                )
            )

    return chunks


def build_vector_store(chunks: list[ChunkItem]) -> None:
    CHROMA_DIR.mkdir(parents=True, exist_ok=True)

    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    embedder = SentenceTransformerEmbeddingFunction(model_name=EMBED_MODEL)

    try:
        client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass

    collection = client.create_collection(
        name=COLLECTION_NAME,
        embedding_function=embedder,
    )

    collection.add(
        ids=[c.chunk_id for c in chunks],
        documents=[c.text for c in chunks],
        metadatas=[{"faq_question_no": c.faq_question_no, "page": c.page} for c in chunks],
    )


def ingest_faq() -> dict[str, Any]:
    pages = extract_pdf_text(FAQ_FILE)
    chunks = chunk_pages(pages)
    build_vector_store(chunks)

    return {
        "pdf_file": str(FAQ_FILE),
        "pages_indexed": len(pages),
        "chunks_indexed": len(chunks),
        "chroma_path": str(CHROMA_DIR),
        "collection": COLLECTION_NAME,
    }


if __name__ == "__main__":
    result = ingest_faq()
    print(result)
