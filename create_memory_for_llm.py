"""
Index builder for the AI Medical RAG Chatbot.

Features:
- Reads PDFs from the data/ directory (configurable via --glob)
- Splits text using RecursiveCharacterTextSplitter
- Embeds with Google Gemini embeddings (text-embedding-004 by default)
- Stores vectors in a FAISS index saved to vectorstore/db_faiss
- Idempotent (replaces index) unless --append is provided

Usage:
  uv run python create_memory_for_llm.py \
    --chunk-size 1000 --chunk-overlap 150 --glob "data/*.pdf"

Environment variables (.env supported):
  GEMINI_API_KEY, EMBEDDING_MODEL, CHUNK_SIZE, CHUNK_OVERLAP
"""

from __future__ import annotations

import argparse
import glob
import os
import sys
import time
import random
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import List, Sequence, Tuple

from dotenv import load_dotenv
from rich.console import Console
from rich.traceback import install as rich_install

# LangChain core/community imports
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS

import google.generativeai as genai


DEFAULT_DATA_GLOB = "data/*.pdf"
VECTORSTORE_DIR = Path("vectorstore/db_faiss")

console = Console(highlight=False)
rich_install(show_locals=True)


class GeminiEmbeddingsLite(Embeddings):
    """Minimal Gemini embeddings wrapper for LangChain's Embeddings interface."""

    def __init__(
        self,
        model: str = "models/text-embedding-004",
        api_key: str | None = None,
        max_workers: int | None = None,
    ) -> None:
        self.model = model
        if api_key:
            genai.configure(api_key=api_key)
        # Default workers from env or 4
        self.max_workers = (
            max_workers
            if max_workers is not None
            else int(os.getenv("EMBED_WORKERS", "4"))
        )

    def _embed_once(self, text: str) -> List[float]:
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

    def _embed_with_retry(self, text: str, max_retries: int = 5) -> List[float]:
        delay = 1.0
        for attempt in range(1, max_retries + 1):
            try:
                return self._embed_once(text)
            except Exception as exc:  # noqa: BLE001
                if attempt == max_retries:
                    raise
                console.print(
                    f"[WARN] embed retry {attempt}/{max_retries} after error: {exc}"
                )
                time.sleep(delay + random.uniform(0, 0.5))
                delay *= 2

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        try:
            total = len(texts)
            console.print(
                f"[INFO] Embedding {total} chunks with {self.max_workers} workers…"
            )
            vectors: List[List[float]] = [None] * total  # type: ignore[list-item]
            with ThreadPoolExecutor(max_workers=self.max_workers) as ex:
                futures = {
                    ex.submit(self._embed_with_retry, t): idx
                    for idx, t in enumerate(texts)
                }
                done = 0
                for fut in as_completed(futures):
                    idx = futures[fut]
                    vectors[idx] = fut.result()
                    done += 1
                    if done % 25 == 0 or done == total:
                        console.print(f"[INFO] Embedded {done}/{total}")
            return vectors  # type: ignore[return-value]
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(f"Gemini embed_documents failed: {exc}")

    def embed_query(self, text: str) -> List[float]:
        try:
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
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(f"Gemini embed_query failed: {exc}")


@dataclass
class IngestionConfig:
    chunk_size: int
    chunk_overlap: int
    data_glob: str
    append: bool
    embedding_model: str


def _load_pdfs(paths: Sequence[str]) -> List[Document]:
    documents: List[Document] = []
    for path in paths:
        loader = PyPDFLoader(path)
        try:
            docs = loader.load()
        except Exception as exc:  # noqa: BLE001
            console.print(f"[WARN] Failed to load {path}: {exc}")
            continue
        # Normalize metadata
        for d in docs:
            meta = dict(d.metadata or {})
            meta["source"] = os.path.basename(meta.get("source", path))
            # Ensure page is 1-based for display
            if "page" in meta:
                try:
                    meta["page"] = int(meta["page"]) + 1
                except Exception:  # noqa: BLE001
                    pass
            d.metadata = meta
        documents.extend(docs)
    return documents


def _split_documents(
    documents: List[Document], chunk_size: int, chunk_overlap: int
) -> List[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", " ", ""],
    )
    return splitter.split_documents(documents)


def _ensure_vectorstore_dir() -> None:
    VECTORSTORE_DIR.mkdir(parents=True, exist_ok=True)


def _build_or_append_index(
    chunks: List[Document], embeddings: Embeddings, append: bool
) -> Tuple[FAISS, int]:
    """Build a new FAISS index or append to an existing one.

    Returns tuple (index, num_added)
    """
    _ensure_vectorstore_dir()
    if append and (VECTORSTORE_DIR / "index.faiss").exists():
        try:
            vs = FAISS.load_local(
                str(VECTORSTORE_DIR),
                embeddings,
                allow_dangerous_deserialization=True,
            )
        except Exception as exc:  # noqa: BLE001
            print(
                f"[WARN] Failed to load existing index for append: {exc}. Rebuilding."
            )
            vs = FAISS.from_documents([], embeddings)
        vs.add_documents(chunks)
        num_added = len(chunks)
    else:
        vs = FAISS.from_documents(chunks, embeddings)
        num_added = len(chunks)
    vs.save_local(str(VECTORSTORE_DIR))
    return vs, num_added


def _summarize(documents: List[Document], chunks: List[Document]) -> str:
    num_docs = len(documents)
    num_chunks = len(chunks)
    faiss_idx = VECTORSTORE_DIR / "index.faiss"
    idx_size = faiss_idx.stat().st_size if faiss_idx.exists() else 0
    return (
        f"Processed {num_docs} documents into {num_chunks} chunks. "
        f"Saved FAISS index to {VECTORSTORE_DIR} ({idx_size / (1024*1024):.2f} MB)."
    )


def parse_args(argv: Sequence[str] | None = None) -> IngestionConfig:
    load_dotenv(override=False)
    parser = argparse.ArgumentParser(
        description="Build or update FAISS index from PDFs."
    )
    parser.add_argument(
        "--chunk-size", type=int, default=int(os.getenv("CHUNK_SIZE", "1000"))
    )
    parser.add_argument(
        "--chunk-overlap",
        type=int,
        default=int(os.getenv("CHUNK_OVERLAP", "150")),
    )
    parser.add_argument(
        "--append",
        action="store_true",
        help="Append to existing index instead of replacing.",
    )
    parser.add_argument(
        "--glob",
        dest="data_glob",
        type=str,
        default=DEFAULT_DATA_GLOB,
        help="Glob for PDFs.",
    )
    args = parser.parse_args(argv)

    embedding_model = os.getenv("EMBEDDING_MODEL", "models/text-embedding-004")

    return IngestionConfig(
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
        data_glob=args.data_glob,
        append=args.append,
        embedding_model=embedding_model,
    )


def main(argv: Sequence[str] | None = None) -> None:
    cfg = parse_args(argv)
    load_dotenv(override=False)

    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        print(
            "[ERROR] GEMINI_API_KEY is not set. Create a .env or set the environment variable.",
            file=sys.stderr,
        )
        sys.exit(1)

    genai.configure(api_key=api_key)

    pdf_paths = sorted(glob.glob(cfg.data_glob))
    if not pdf_paths:
        print(
            f"[ERROR] No PDFs found for glob: {cfg.data_glob}. Drop PDFs into data/ and try again.",
            file=sys.stderr,
        )
        sys.exit(2)

    console.print(f"[INFO] Loading {len(pdf_paths)} PDF files...")
    documents = _load_pdfs(pdf_paths)
    if not documents:
        console.print("[ERROR] No pages loaded from PDFs. Aborting.")
        sys.exit(3)

    console.print(
        f"[INFO] Splitting into chunks (size={cfg.chunk_size}, overlap={cfg.chunk_overlap})..."
    )
    chunks = _split_documents(documents, cfg.chunk_size, cfg.chunk_overlap)

    console.print(
        f"[INFO] Creating embeddings with model '{cfg.embedding_model}'..."
    )
    try:
        embeddings = GeminiEmbeddingsLite(
            model=cfg.embedding_model, api_key=api_key
        )
    except Exception as exc:  # noqa: BLE001
        console.print(f"[ERROR] Failed to initialize embeddings: {exc}")
        sys.exit(4)

    console.print("[INFO] Building FAISS index... This may take a moment.")
    try:
        vs, num_added = _build_or_append_index(chunks, embeddings, cfg.append)
    except Exception as exc:  # noqa: BLE001
        console.print(f"[ERROR] Failed while embedding and indexing: {exc}")
        sys.exit(5)
    _ = vs  # silence unused warning; kept for future enhancements

    console.print("[INFO] " + _summarize(documents, chunks))
    console.print(f"[INFO] Added {num_added} chunks to the index.")


if __name__ == "__main__":
    main()
