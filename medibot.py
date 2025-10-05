from __future__ import annotations

import os
import subprocess
from pathlib import Path
from typing import List, Tuple

import streamlit as st
from dotenv import load_dotenv
from rich.console import Console
from rich.traceback import install as rich_install

from connect_memory_with_llm import (
    retrieve_context,
    build_prompt,
    stream_gemini_chat,
)


APP_TITLE = "AI Medical RAG Chatbot"
VECTORSTORE_DIR = Path("vectorstore/db_faiss")
console = Console(highlight=False)
rich_install(show_locals=True)


def ensure_session_state() -> None:
    if "messages" not in st.session_state:
        st.session_state.messages = []  # list[dict(role, content)]
    if "params" not in st.session_state:
        st.session_state.params = {
            "model": os.getenv("GEMINI_MODEL", "gemini-2.5-flash"),
            "temperature": float(os.getenv("TEMPERATURE", "0.1")),
            "top_k": int(os.getenv("TOP_K", "4")),
            "score_threshold": 0.0,
        }
    if "index_ready" not in st.session_state:
        st.session_state.index_ready = (
            VECTORSTORE_DIR / "index.faiss"
        ).exists()


def sidebar_controls() -> None:
    with st.sidebar:
        st.header("Settings")
        gem_api = st.text_input(
            "Gemini API Key",
            type="password",
            value=os.getenv("GEMINI_API_KEY", ""),
        )
        if gem_api:
            os.environ["GEMINI_API_KEY"] = gem_api

        st.session_state.params["model"] = st.selectbox(
            "Gemini Model",
            ["gemini-2.5-flash", "gemini-1.5-pro"],
            index=(
                ["gemini-2.5-flash", "gemini-1.5-pro"].index(
                    st.session_state.params["model"]
                )
                if st.session_state.params["model"]
                in ["gemini-2.5-flash", "gemini-1.5-pro"]
                else 0
            ),
        )
        st.session_state.params["temperature"] = st.slider(
            "Temperature",
            0.0,
            1.0,
            st.session_state.params["temperature"],
            0.05,
        )
        st.session_state.params["top_k"] = st.slider(
            "Top K", 1, 10, st.session_state.params["top_k"], 1
        )
        st.session_state.params["score_threshold"] = st.number_input(
            "Score threshold (lower is more similar; 0 to disable)",
            min_value=0.0,
            max_value=5.0,
            value=float(st.session_state.params["score_threshold"]),
            step=0.05,
        )

        st.divider()
        if st.button("(Re)build index"):
            with st.status("Rebuilding index...", expanded=True) as status:
                status.write("Starting ingestion of PDFs from data/…")
                try:
                    # Run as a subprocess to avoid blocking UI with imports
                    result = subprocess.run(
                        ["python", "create_memory_for_llm.py"],
                        capture_output=True,
                        text=True,
                        check=False,
                    )
                    if result.returncode == 0:
                        status.update(
                            label="Index built successfully", state="complete"
                        )
                        st.session_state.index_ready = True
                        st.success(result.stdout)
                    else:
                        status.update(label="Index build failed", state="error")
                        st.error(result.stderr or result.stdout)
                except Exception as exc:  # noqa: BLE001
                    status.update(label="Index build failed", state="error")
                    st.error(f"Failed to run ingestion: {exc}")


def render_disclaimer() -> None:
    st.markdown(
        """
        <div style="padding:0.75rem;border:1px solid #f39c12;background:#fff8e1;border-radius:8px;">
        <strong>Medical Disclaimer:</strong> This chatbot provides educational information only and is not a substitute for professional medical advice, diagnosis, or treatment. Always consult a qualified healthcare provider with questions about a medical condition.
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_chat() -> None:
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    if query := st.chat_input(
        "Ask a medical question based on your documents…"
    ):
        st.session_state.messages.append({"role": "user", "content": query})
        with st.chat_message("user"):
            st.markdown(query)

        with st.chat_message("assistant"):
            with st.spinner("Thinking…"):
                params = st.session_state.params
                history: List[Tuple[str, str]] = [
                    (m["content"], st.session_state.messages[i + 1]["content"])  # type: ignore[index]
                    for i, m in enumerate(st.session_state.messages[:-1])
                    if m["role"] == "user"
                    and i + 1 < len(st.session_state.messages)
                    and st.session_state.messages[i + 1]["role"] == "assistant"
                ]
                # Retrieve first so we can stream answer while showing sources later
                try:
                    th = float(params.get("score_threshold", 0.0))
                    docs, scores = retrieve_context(
                        query,
                        top_k=int(params["top_k"]),
                        score_threshold=th if th > 0 else None,
                    )
                except Exception as exc:  # noqa: BLE001
                    st.error(str(exc))
                    return

                prompt = build_prompt(query, docs, history)

                # Stream tokens
                container = st.empty()
                full_text = ""
                try:
                    console.print("[INFO] Streaming tokens from Gemini…")
                    for token in stream_gemini_chat(
                        prompt,
                        model=params["model"],
                        temperature=float(params["temperature"]),
                        api_key=os.getenv("GEMINI_API_KEY", ""),
                    ):
                        full_text += token
                        container.markdown(full_text)
                except Exception as exc:  # noqa: BLE001
                    console.print(f"[ERROR] Gemini streaming failed: {exc}")
                    st.error(f"Gemini streaming failed: {exc}")
                    return

                st.session_state.messages.append(
                    {"role": "assistant", "content": full_text}
                )

                if docs:
                    with st.expander("Sources"):
                        for i, (d, s) in enumerate(zip(docs, scores)):
                            meta = d.metadata or {}
                            st.markdown(
                                f"**{i+1}.** {meta.get('source')} (page {meta.get('page')}) — score: {s}\n\n"
                                f"<small>{d.page_content[:400]}…</small>",
                                unsafe_allow_html=True,
                            )


def main() -> None:
    load_dotenv(override=False)
    st.set_page_config(page_title=APP_TITLE, page_icon="🩺", layout="wide")
    ensure_session_state()

    st.title(APP_TITLE)
    render_disclaimer()
    sidebar_controls()

    if not st.session_state.index_ready:
        st.info(
            "No vector index found. Use the sidebar to build the index from PDFs in data/."
        )
    render_chat()


if __name__ == "__main__":
    main()
