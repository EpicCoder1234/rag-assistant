
# RAG Assistant

A local Retrieval-Augmented Generation (RAG) chatbot powered by Google Gemini. Drop documents into the `documents/` folder, index them once, and ask questions — the assistant will answer using only what's in your documents.

## How it works

```
documents/ → indexer.py → ChromaDB (local vector store)
                                  ↓
            retriever.py → embed query → find similar chunks → Gemini → answer
```

1. **Indexer** reads your `.txt` and `.pdf` files, splits them into overlapping chunks, embeds each chunk using Gemini's embedding model, and stores the vectors in a local ChromaDB database.
2. **Retriever** embeds your question, finds the most relevant chunks via cosine similarity, injects them as context into a Gemini prompt, and returns a grounded answer.

## Setup

### 1. Clone and create a virtual environment

```bash
git clone <your-repo-url>
cd rag-assistant
python -m venv .venv
.venv\Scripts\activate   # Windows
# source .venv/bin/activate  # macOS/Linux
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Add your Gemini API key

Create a `.env` file in the project root:

```
GEMINI_API_KEY=your_api_key_here
```

Get a free key at [aistudio.google.com](https://aistudio.google.com).

### 4. Add documents

Place any `.txt` or `.pdf` files inside the `documents/` folder.

## Usage

### Step 1 — Index your documents

Run this once (and re-run whenever you add or change documents):

```bash
python indexer.py
```

### Step 2 — Start the assistant

```bash
python retriever.py
```

Then type your questions. Special commands:

| Command | Action |
|---|---|
| `sources` | Show which document chunks were used in the last answer |
| `quit` / `exit` / `q` | Exit the assistant |

## Project structure

```
rag-assistant/
├── documents/          # Put your .txt and .pdf files here
├── chroma_db/          # Auto-generated local vector database (gitignored)
├── indexer.py          # Loads, chunks, embeds, and stores documents
├── retriever.py        # Interactive RAG chat loop
├── requirements.txt
└── .env                # Your API key (gitignored)
```

## Models used

| Purpose | Model |
|---|---|
| Embeddings | `gemini-embedding-001` |
| Chat / answers | `gemini-2.0-flash` |

## Dependencies

- [`google-genai`](https://github.com/googleapis/python-genai) — Official Gemini SDK
- [`chromadb`](https://www.trychroma.com/) — Local vector database
- [`pypdf`](https://pypdf.readthedocs.io/) — PDF text extraction
- [`python-dotenv`](https://pypi.org/project/python-dotenv/) — `.env` file loading
