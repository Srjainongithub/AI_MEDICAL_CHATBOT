"""
Retrieval + LLM orchestration for the AI Medical RAG Chatbot.

Provides a single entry function `answer_question` which:
- Loads FAISS index from `vectorstore/db_faiss`
- Retrieves top-k relevant chunks
- Composes a grounded prompt with a medical disclaimer
- Calls Google Gemini (free API) to generate an answer
- Returns the answer, citations, used chunks, and token info if available
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Tuple

from dotenv import load_dotenv
from rich.console import Console
from rich.traceback import install as rich_install
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
import google.generativeai as genai
from langchain_core.embeddings import Embeddings


VECTORSTORE_DIR = Path("vectorstore/db_faiss")
console = Console(highlight=False)
rich_install(show_locals=True)


@dataclass
class Citation:
    source: str
    page: int | None
    score: float | None


def _format_prompt(
    question: str,
    context_docs: List[Document],
    chat_history: List[Tuple[str, str]],
) -> str:
    system_instructions = (
        "You are a helpful medical information assistant. You are NOT a doctor and do not provide medical diagnoses. "
        "Use only the provided CONTEXT to answer. If the answer is not in the context, say you don't know and suggest consulting a medical professional. "
        "Cite sources with filename and page numbers."
    )

    history_str = "\n".join(
        [f"User: {u}\nAssistant: {a}" for u, a in chat_history[-6:]]
    )
    context_str = "\n\n".join(
        [
            f"Source: {d.metadata.get('source')} (page {d.metadata.get('page')})\n{d.page_content}"
            for d in context_docs
        ]
    )

    user_prompt = (
        f"SYSTEM:\n{system_instructions}\n\n"
        f"PREVIOUS CHAT (may be incomplete):\n{history_str}\n\n"
        f"CONTEXT (use for grounding and citations):\n{context_str}\n\n"
        f"QUESTION: {question}\n\n"
        "Respond with a concise, factual answer grounded in the CONTEXT, followed by a 'Sources' section listing 'filename (page), score if available'."
    )
    return user_prompt


def _call_gemini_chat(
    prompt: str, model: str, temperature: float, api_key: str
) -> Tuple[str, Dict[str, Any]]:
    genai.configure(api_key=api_key)
    generation_config = {"temperature": temperature}
    mdl = genai.GenerativeModel(
        model_name=model, generation_config=generation_config
    )
    resp = mdl.generate_content([prompt])
    return (resp.text or ""), {}


def stream_gemini_chat(
    prompt: str, model: str, temperature: float, api_key: str
):
    """Yield tokens using Gemini streaming API."""
    genai.configure(api_key=api_key)
    generation_config = {"temperature": temperature}
    mdl = genai.GenerativeModel(
        model_name=model, generation_config=generation_config
    )
    stream = mdl.generate_content([prompt], stream=True)
    for chunk in stream:
        try:
            if hasattr(chunk, "text") and chunk.text:
                yield chunk.text
        except Exception:
            continue


class GeminiEmbeddingsLite(Embeddings):
    def __init__(
        self,
        model: str = "models/text-embedding-004",
        api_key: str | None = None,
    ) -> None:
        self.model = model
        if api_key:
            genai.configure(api_key=api_key)

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        vectors: List[List[float]] = []
        for t in texts:
            res = genai.embed_content(model=self.model, content=t)
            vec = (
                res.get("embedding")
                if isinstance(res, dict)
                else getattr(res, "embedding", None)
            )
            if isinstance(vec, dict) and "values" in vec:
                vec = vec.get("values")
            if not vec:
                raise ValueError("Embedding response missing 'embedding' field")
            vectors.append(vec)  # type: ignore[arg-type]
        return vectors

    def embed_query(self, text: str) -> List[float]:
        res = genai.embed_content(model=self.model, content=text)
        vec = (
            res.get("embedding")
            if isinstance(res, dict)
            else getattr(res, "embedding", None)
        )
        if isinstance(vec, dict) and "values" in vec:
            vec = vec.get("values")
        if not vec:
            raise ValueError("Embedding response missing 'embedding' field")
        return vec  # type: ignore[return-value]


def _retrieve(
    query: str, k: int, score_threshold: float | None = None
) -> Tuple[List[Document], List[float]]:
    if not (VECTORSTORE_DIR / "index.faiss").exists():
        msg = f"Vectorstore not found at {VECTORSTORE_DIR}. Build the index from the sidebar or run the ingestion script."
        console.print(f"[ERROR] {msg}")
        raise FileNotFoundError(msg)

    # Embeddings must match those used during indexing
    embeddings = GeminiEmbeddingsLite(
        model=os.getenv("EMBEDDING_MODEL", "models/text-embedding-004"),
        api_key=os.getenv("GEMINI_API_KEY"),
    )
    console.print("[INFO] Loading FAISS index and retrieving…")
    vs = FAISS.load_local(
        str(VECTORSTORE_DIR), embeddings, allow_dangerous_deserialization=True
    )
    docs_and_scores = vs.similarity_search_with_score(query, k=k)
    # Lower score is more similar for FAISS L2 distance
    if score_threshold is not None and score_threshold > 0:
        docs_and_scores = [
            (d, s) for d, s in docs_and_scores if float(s) <= score_threshold
        ]
    documents = [d for d, _ in docs_and_scores]
    scores = [float(s) for _, s in docs_and_scores]
    return documents, scores


def retrieve_context(
    query: str, top_k: int, score_threshold: float | None = None
) -> Tuple[List[Document], List[float]]:
    return _retrieve(query, k=top_k, score_threshold=score_threshold)


def build_prompt(
    question: str, docs: List[Document], chat_history: List[Tuple[str, str]]
) -> str:
    return _format_prompt(question, docs, chat_history)


def answer_question(
    query: str,
    chat_history: List[Tuple[str, str]] | None = None,
    top_k: int = 4,
    temperature: float = 0.1,
    model: str | None = None,
    score_threshold: float | None = None,
) -> Dict[str, Any]:
    """Answer a question using RAG over the FAISS index.

    Returns a dictionary with keys: final_answer, citations, used_chunks, token_counts.
    """
    load_dotenv(override=False)
    start = time.time()

    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        return {
            "final_answer": "Gemini API key is missing. Please set GEMINI_API_KEY in your environment or via the sidebar.",
            "citations": [],
            "used_chunks": [],
            "token_counts": {},
            "error": True,
        }
    model_name = model or os.getenv("GEMINI_MODEL", "gemini-1.5-flash")

    try:
        docs, scores = _retrieve(
            query, k=top_k, score_threshold=score_threshold
        )
    except FileNotFoundError as exc:
        console.print(f"[ERROR] Retrieval failed: {exc}")
        return {
            "final_answer": str(exc),
            "citations": [],
            "used_chunks": [],
            "token_counts": {},
            "error": True,
        }
    except Exception as exc:  # noqa: BLE001
        console.print(f"[ERROR] Failed to retrieve from index: {exc}")
        return {
            "final_answer": f"Failed to retrieve from index: {exc}",
            "citations": [],
            "used_chunks": [],
            "token_counts": {},
            "error": True,
        }

    prompt = _format_prompt(query, docs, chat_history or [])

    try:
        console.print(
            f"[INFO] Calling Gemini model '{model_name}' with temperature={temperature}…"
        )
        answer, usage = _call_gemini_chat(
            prompt, model=model_name, temperature=temperature, api_key=api_key
        )
    except Exception as exc:  # noqa: BLE001
        console.print(f"[ERROR] Gemini generation failed: {exc}")
        return {
            "final_answer": f"Gemini generation failed: {exc}",
            "citations": [],
            "used_chunks": [],
            "token_counts": {},
            "error": True,
        }

    citations: List[Dict[str, Any]] = []
    for d, s in zip(docs, scores):
        citations.append(
            {
                "source": d.metadata.get("source"),
                "page": d.metadata.get("page"),
                "score": float(s) if s is not None else None,
            }
        )

    end = time.time()
    meta = {"latency_s": round(end - start, 3)}
    meta.update(usage or {})

    return {
        "final_answer": answer,
        "citations": citations,
        "used_chunks": docs,
        "token_counts": meta,
        "error": False,
    }
