# AI Medical RAG Chatbot (Streamlit + FAISS + LangChain)

A private, local-first Retrieval-Augmented Generation (RAG) chatbot tailored for medical PDFs. It ingests PDFs from `data/`, builds a FAISS vector index on disk, and serves a Streamlit chat UI that answers questions grounded in the indexed content. Google Gemini provides the default LLM and embeddings.

Features

- Ingest PDFs from `data/` with filename and page metadata
- Chunking via RecursiveCharacterTextSplitter (configurable)
- Embeddings via Gemini (default: `text-embedding-004`)
- FAISS CPU vectorstore persisted to `vectorstore/db_faiss/`
- Retrieval-augmented chat with top-k retrieval and citations
- Streamlit UI: chat, parameter controls, reindex button, sources preview
- Environment-driven config with `.env`

Quickstart

```bash
# Using uv (https://github.com/astral-sh/uv)
uv sync
cp .env.example .env
# Edit .env to add GEMINI_API_KEY

# Drop your PDFs into data/
uv run python create_memory_for_llm.py
uv run streamlit run medibot.py
```

Environment

```
GEMINI_API_KEY=
GEMINI_MODEL=gemini-1.5-flash
EMBEDDING_MODEL=models/text-embedding-004
CHUNK_SIZE=1000
CHUNK_OVERLAP=150
TOP_K=4
TEMPERATURE=0.1
```

LOG_LEVEL=INFO

Architecture (ASCII)

```
[PDFs in data/] --PyPDF--> [LangChain Documents] --TextSplitter--> [Chunks]
   |                                                          |
   +------------------------- Gemini Embeddings --------------+
                                                               \
                                                                v
                                                         [FAISS Index on Disk]
                                                                |
                                                                v
                                                     [Retriever + Gemini LLM]
                                                                |
                                                                v
                                                           [Streamlit Chat]
```

Commands

- Build index: `uv run python create_memory_for_llm.py`
- Run app: `uv run streamlit run medibot.py`

How to get a Gemini API key

- Go to Google AI Studio: `https://aistudio.google.com/app/apikey`
- Sign in with your Google account
- Click “Create API key” and copy the key
- Paste it into your `.env` as `GEMINI_API_KEY=`

Changing models and parameters

- In `.env` set `GEMINI_MODEL`, `EMBEDDING_MODEL`, `CHUNK_SIZE`, `CHUNK_OVERLAP`, `TOP_K`, `TEMPERATURE`.
- In the Streamlit sidebar, you can override model, temperature, top_k, and score threshold.

Troubleshooting

- FAISS install errors on macOS: ensure Command Line Tools are installed: `xcode-select --install`.
- 401 Unauthorized: verify `GEMINI_API_KEY` is set and valid.
- No PDFs found: place PDFs under `data/` or pass `--glob "data/*.pdf"` to the ingestion script.
- Index missing: build the index via the sidebar or run the ingestion script.

Disclaimer
This chatbot is for educational purposes only. It does not provide medical advice, diagnosis, or treatment. Always consult a qualified healthcare professional for medical concerns.
