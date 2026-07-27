# backend/app.py
import os
import shutil
from fastapi import FastAPI, UploadFile, File, HTTPException, Body
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from typing import Optional

from backend.config import UPLOAD_DIR, INDEX_DIR
from backend.rag_pipeline import rebuild_index, query_knowledge_base

app = FastAPI(
    title="RAG Personal Knowledge Assistant API",
    description="Backend API for document parsing, FAISS vector indexing, and GenAI LLM orchestration.",
    version="1.0.0"
)

# Enable CORS so the app is accessible from other origins if run separately
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class QueryRequest(BaseModel):
    query: str
    provider: str
    apiKey: Optional[str] = ""
    modelName: Optional[str] = ""
    ollamaUrl: Optional[str] = ""

# --- API ENDPOINTS ---

@app.post("/api/upload")
async def upload_document(file: UploadFile = File(...)):
    """Uploads a PDF, DOCX, or TXT file and triggers a FAISS vector index rebuild."""
    filename = file.filename
    _, ext = os.path.splitext(filename.lower())
    
    if ext not in [".pdf", ".docx", ".doc", ".txt"]:
        raise HTTPException(
            status_code=400, 
            detail="Unsupported file extension. Only .pdf, .docx, and .txt files are supported."
        )
    
    # Save the file to uploads folder
    file_path = os.path.join(UPLOAD_DIR, filename)
    try:
        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to save file: {str(e)}")
    
    # Rebuild the FAISS index to include the new file
    try:
        total_chunks = rebuild_index()
    except Exception as e:
        # If indexing failed, remove the uploaded file to keep index and uploads in sync
        if os.path.exists(file_path):
            os.remove(file_path)
        raise HTTPException(status_code=500, detail=f"Failed to parse and index document: {str(e)}")
        
    return {
        "status": "success",
        "message": f"Successfully uploaded and indexed '{filename}'",
        "filename": filename,
        "chunks_created": total_chunks
    }

@app.post("/api/query")
async def query_knowledge(request: QueryRequest):
    """Submits a query to the RAG pipeline using the selected LLM provider."""
    if not request.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty.")
        
    try:
        results = query_knowledge_base(
            query=request.query,
            provider=request.provider,
            api_key=request.apiKey,
            model_name=request.modelName,
            ollama_url=request.ollamaUrl
        )
        return results
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error executing RAG query: {str(e)}")

@app.get("/api/documents")
async def list_documents():
    """Lists all currently uploaded and indexed files."""
    if not os.path.exists(UPLOAD_DIR):
        return {"documents": []}
        
    documents = []
    files = [f for f in os.listdir(UPLOAD_DIR) if os.path.isfile(os.path.join(UPLOAD_DIR, f))]
    
    for file_name in files:
        file_path = os.path.join(UPLOAD_DIR, file_name)
        stat = os.stat(file_path)
        documents.append({
            "name": file_name,
            "size_bytes": stat.st_size,
            "modified_time": stat.st_mtime
        })
        
    return {"documents": documents}

@app.delete("/api/documents/{filename}")
async def delete_document(filename: str):
    """Deletes a document from uploads and rebuilds the FAISS index."""
    file_path = os.path.join(UPLOAD_DIR, filename)
    if not os.path.exists(file_path):
        raise HTTPException(status_code=404, detail=f"File '{filename}' not found.")
        
    try:
        os.remove(file_path)
        # Re-index the remaining files
        total_chunks = rebuild_index()
        return {
            "status": "success",
            "message": f"Successfully deleted '{filename}' and updated database.",
            "remaining_chunks": total_chunks
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to delete document: {str(e)}")

@app.post("/api/clear")
async def clear_all():
    """Resets the assistant: deletes all uploaded files and clears the FAISS index."""
    try:
        # Clear uploads folder
        if os.path.exists(UPLOAD_DIR):
            for f in os.listdir(UPLOAD_DIR):
                path = os.path.join(UPLOAD_DIR, f)
                if os.path.isfile(path):
                    os.remove(path)
                    
        # Rebuild index (which deletes existing database files since uploads is now empty)
        rebuild_index()
        return {"status": "success", "message": "Knowledge base successfully reset."}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to clear knowledge base: {str(e)}")

# Mount static frontend files (must be defined AFTER API endpoints)
frontend_dir = os.path.join(os.path.dirname(UPLOAD_DIR), "frontend")
if os.path.exists(frontend_dir):
    app.mount("/", StaticFiles(directory=frontend_dir, html=True), name="frontend")
else:
    print(f"Warning: Frontend directory '{frontend_dir}' not found yet. Frontend hosting disabled.")
