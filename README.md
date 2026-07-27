# AETHER | RAG-Powered Personal Knowledge Assistant

AETHER is a modern, high-performance, and private Retrieval-Augmented Generation (RAG) Personal Knowledge Assistant. It allows users to upload documents (PDF, DOCX, TXT), split them into overlapping semantic chunks, compute dense vector embeddings locally on CPU, index them using a FAISS vector database, and perform interactive QA with a selection of open-source and cloud LLMs.

---

## Key Features

1. **Local Offline Embeddings**: Computes 384-dimensional dense vectors using a local Hugging Face `sentence-transformers/all-MiniLM-L6-v2` model running fully on CPU. No API keys or tokens are required for ingestion!
2. **Incremental Vector Ingestion & Synchronization**: Intelligently updates, saves, and re-indexes the FAISS database whenever new files are uploaded or existing documents are removed.
3. **Multi-LLM Engine Routing**: Support for five popular LLM options, configured dynamically in the UI:
   - **Hugging Face Serverless Inference API (Free)**: Access high-quality open models (like Mistral-7B, LLaMA-3-8B) with zero local overhead.
   - **Local Offline Causal LM (Offline CPU)**: Runs quantized models (like Qwen-2.5-0.5B, TinyLlama-1.1B) locally using PyTorch.
   - **Google Gemini API**: REST-based integration with Gemini 1.5 Flash.
   - **OpenAI API**: REST-based integration with GPT-4o-mini.
   - **Local Ollama**: Interacts with your local Ollama daemon (e.g. `llama3`, `mistral`) running at `http://localhost:11434`.
4. **Bespoke Glassmorphic Frontend**: A premium, responsive single-page web interface built using HTML5, Vanilla CSS3, and ES6 JavaScript, served directly by the FastAPI backend.
5. **Retrieval Inspector (Visual Citations)**: A visual debugger panel next to each answer showing the exact chunks retrieved, the source document name, and the similarity match confidence percentage.
6. **Secure Local Settings**: API tokens and credentials are saved in the user's browser `localStorage`, keeping them safe and never hardcoded in the backend directory.

---

## Architecture Flow

```mermaid
graph TD
    A[User Document: PDF, DOCX, TXT] --> B(Text Extraction Engine)
    B --> C(Recursive Chunker: 600 char size, 80 char overlap)
    C --> D(HuggingFaceEmbeddings: all-MiniLM-L6-v2)
    D --> E[(FAISS Vector Database)]
    
    F[User Query] --> G(HuggingFaceEmbeddings)
    G --> H(Vector Similarity Search)
    E --> H
    H --> I(Top-K Chunks + Source Metadata)
    I --> J(Structured RAG Prompt Builder)
    F --> J
    J --> K[LLM Router Engine]
    K -->|HF Serverless API| L(Mistral-7B / LLaMA-3)
    K -->|Local Causal LM| M(Offline TinyLlama / Qwen)
    K -->|Cloud API| N(Gemini / OpenAI)
    K -->|Local API| O(Ollama)
    L & M & N & O --> P(Synthesized Response + Sources)
    P --> Q[Frontend UI Inspector]
```

---

## Installation & Setup

### 1. Prerequisites
Ensure you have **Python 3.10+** installed.

### 2. Install Dependencies
Run the following command in your terminal to install the necessary libraries:
```bash
pip install -r requirements.txt
```

### 3. Start the Server
Run the bootstrap runner script:
```bash
python run.py
```

The application will start, index any files already in the `uploads` directory, and be accessible in your web browser at:
👉 **[http://127.0.0.1:8000](http://127.0.0.1:8000)**

---

## API Documentation

- `POST /api/upload`: Receives a file (FormData `file`), saves it to `uploads/`, processes its contents, splits text into chunks, computes embeddings, and re-indexes the vector database.
- `POST /api/query`: Receives JSON payload with `query`, `provider`, and optional settings. Returns `answer` and `sources` lists.
- `GET /api/documents`: Returns lists of all indexed documents (name, size, modification date).
- `DELETE /api/documents/{filename}`: Removes a document from storage and triggers a database re-index.
- `POST /api/clear`: Resets the database and deletes all uploaded files.
