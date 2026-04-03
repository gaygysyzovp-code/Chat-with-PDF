# AI PDF Chatbot (LangChain + GPT-4o)

This is a Retrieval-Augmented Generation (RAG) application that allows users to upload PDF documents and chat with them using AI.

## Features
- PDF Processing: Splits large documents into manageable chunks.
- Vector Search: Uses FAISS for efficient similarity search.
- AI-Powered: Driven by GPT-4o and OpenAI Embeddings.
- Batch Processing: Handles large PDFs by processing them in batches.

## Tech Stack
- Python, Streamlit, LangChain, FAISS, OpenAI (GitHub Models).

## How to Run
1. Clone the repository.
2. Install requirements: `pip install -r requirements.txt`
3. Create a `.env` file and add your `GITHUB_TOKEN`.
4. Run: `streamlit run app.py`