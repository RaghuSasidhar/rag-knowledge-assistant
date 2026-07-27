# run.py
import uvicorn

if __name__ == "__main__":
    print("Starting AETHER RAG Knowledge Copilot server...")
    print("Running on http://127.0.0.1:8000")
    uvicorn.run(
        "backend.app:app",
        host="127.0.0.1",
        port=8000,
        reload=True,
        reload_dirs=["backend"],
        reload_excludes=["uploads", "faiss_index", "__pycache__"]
    )
