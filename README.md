# RAG: Ask Questions About Your PDFs

A Retrieval-Augmented Generation (RAG) pipeline that answers questions
using PDF documents as its knowledge base. It runs locally with Ollama.

## How it works

1. Extract and clean text from a PDF (PyMuPDF)
2. Split the text into chunks (LangChain text splitters)
3. Create embeddings (all-MiniLM-L6-v2) and store them in ChromaDB
4. Find the chunks most relevant to a question
5. Generate an answer with page references (Llama 3.2 3B)

## Setup (Windows)

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
winget install Ollama.Ollama
ollama pull llama3.2:3b
```

## Usage

Set `pdf_path` at the bottom of `ingestion/pipeline.py` to your PDF,
for example `documents/sample.pdf`. Then run these from the project folder:

```
python -m ingestion.pipeline
python -m llm.generator
```

## Project structure

- `ingestion/` - PDF extraction, cleaning, chunking and embedding
- `retrieval/` - searches ChromaDB
- `llm/` - generates answers with Ollama
- `documents/` - source PDFs
- `data/extracted/` - text extracted from the PDFs