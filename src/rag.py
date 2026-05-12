from datetime import datetime
from typing import Any

import chromadb
import requests
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction

from src.config import COLLECTION_NAME, EMBED_MODEL, OLLAMA_MODEL, OLLAMA_URL, TOP_K, CHROMA_DIR


PROMPT_TEMPLATE = """You are an investor support assistant for Sunrise AMC.
Answer only from the provided context.
If the context is insufficient, say: 'I could not find this in the provided FAQ.'
Keep answer brief and clear.

User question:
{question}

Context:
{context}

Return format:
1) Answer
2) Source FAQ Question Number: <number or unknown>
"""


def get_collection():
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    embedder = SentenceTransformerEmbeddingFunction(model_name=EMBED_MODEL)
    return client.get_collection(name=COLLECTION_NAME, embedding_function=embedder)


def retrieve_chunks(query: str, top_k: int = TOP_K) -> dict[str, Any]:
    collection = get_collection()
    result = collection.query(query_texts=[query], n_results=top_k)
    return result


def build_context(retrieval: dict[str, Any]) -> tuple[str, list[dict[str, Any]]]:
    docs = retrieval.get("documents", [[]])[0]
    metas = retrieval.get("metadatas", [[]])[0]

    context_parts: list[str] = []
    sources: list[dict[str, Any]] = []

    for i, (doc, meta) in enumerate(zip(docs, metas), start=1):
        faq_no = str(meta.get("faq_question_no", "unknown"))
        page = meta.get("page", "unknown")
        context_parts.append(f"Chunk {i} | FAQ {faq_no} | Page {page}\n{doc}")
        sources.append({"faq_question_no": faq_no, "page": page})

    return "\n\n".join(context_parts), sources


def call_ollama(prompt: str) -> str:
    resp = requests.post(
        OLLAMA_URL,
        json={"model": OLLAMA_MODEL, "prompt": prompt, "stream": False},
        timeout=120,
    )
    resp.raise_for_status()
    data = resp.json()
    return data.get("response", "").strip()


def answer_query(query: str) -> dict[str, Any]:
    retrieval = retrieve_chunks(query)
    context, sources = build_context(retrieval)
    prompt = PROMPT_TEMPLATE.format(question=query, context=context)
    answer = call_ollama(prompt)

    return {
        "created_at": datetime.utcnow().isoformat() + "Z",
        "query": query,
        "answer": answer,
        "sources": sources,
    }
