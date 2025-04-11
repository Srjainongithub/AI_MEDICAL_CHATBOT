# 🩺 AI Medical Chatbot

An intelligent medical chatbot that answers health-related queries using a custom PDF knowledge base and LLMs.

## 🚀 Features
- Medical Q&A using PDF knowledge
- Hugging Face Mistral 7B integration
- FAISS vector store with LangChain
- Streamlit-based chat UI
- Session memory enabled chat

## 🧠 How It Works
1. Upload and split medical documents
2. Convert text to embeddings with HuggingFace
3. Store vectors in FAISS
4. Use a retrieval-based QA chain to answer questions

## 🖥️ Tech Stack
- Python
- Streamlit
- Hugging Face Transformers
- LangChain
- FAISS

## 📦 Setup Instructions

```bash
git clone https://github.com/your-username/AI_MEDICAL_CHATBOT.git
cd AI_MEDICAL_CHATBOT
pip install -r requirements.txt
streamlit run medibot.py
