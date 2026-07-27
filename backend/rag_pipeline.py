# backend/rag_pipeline.py
import os
import httpx
import json
from typing import List, Dict, Any, Tuple
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

from backend.config import UPLOAD_DIR, INDEX_DIR, EMBEDDING_MODEL
from backend.document_processors import extract_text

# Initialize embeddings locally (runs on CPU)
print("Initializing local HuggingFace embeddings model...")
embeddings_model = HuggingFaceEmbeddings(
    model_name=f"sentence-transformers/{EMBEDDING_MODEL}",
    model_kwargs={'device': 'cpu'}
)
print("Embeddings model ready.")

# Local model cache (global variable for lazy loading of local offline LLM)
_local_llm_pipeline = None

def get_local_llm_pipeline(model_name: str):
    """Lazy-loads the local transformers model for offline generation on CPU."""
    global _local_llm_pipeline
    if _local_llm_pipeline is None:
        print(f"Loading local LLM {model_name} onto CPU...")
        from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
        import torch
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.float32)
        _local_llm_pipeline = pipeline(
            "text-generation",
            model=model,
            tokenizer=tokenizer,
            max_new_tokens=512,
            temperature=0.2,
            do_sample=True
        )
        print("Local LLM pipeline successfully loaded.")
    return _local_llm_pipeline

def rebuild_index() -> int:
    """
    Reads all documents in the uploads folder, processes them, 
    re-chunks them, embeds them, and recreates the FAISS vector store.
    Returns the total number of chunks indexed.
    """
    all_chunks = []
    all_metadatas = []
    
    # List all files in uploads
    if not os.path.exists(UPLOAD_DIR):
        os.makedirs(UPLOAD_DIR, exist_ok=True)
        
    files = [f for f in os.listdir(UPLOAD_DIR) if os.path.isfile(os.path.join(UPLOAD_DIR, f))]
    
    for file_name in files:
        file_path = os.path.join(UPLOAD_DIR, file_name)
        try:
            # Extract text
            text = extract_text(file_path)
            if not text.strip():
                continue
            
            # Split into chunks
            splitter = RecursiveCharacterTextSplitter(chunk_size=600, chunk_overlap=80)
            chunks = splitter.split_text(text)
            
            for chunk in chunks:
                all_chunks.append(chunk)
                all_metadatas.append({"source": file_name})
        except Exception as e:
            print(f"Error processing document {file_name}: {str(e)}")
            continue

    index_faiss_path = os.path.join(INDEX_DIR, "index.faiss")
    
    if not all_chunks:
        # Clear index on disk if no documents remain
        if os.path.exists(index_faiss_path):
            try:
                os.remove(index_faiss_path)
                os.remove(os.path.join(INDEX_DIR, "index.pkl"))
            except Exception as e:
                print(f"Error deleting index files: {str(e)}")
        return 0

    # Create new FAISS index
    db = FAISS.from_texts(all_chunks, embeddings_model, metadatas=all_metadatas)
    db.save_local(INDEX_DIR)
    
    return len(all_chunks)

def load_vector_store() -> FAISS:
    """Loads the FAISS index if it exists, otherwise returns None."""
    index_faiss_path = os.path.join(INDEX_DIR, "index.faiss")
    if os.path.exists(index_faiss_path):
        return FAISS.load_local(INDEX_DIR, embeddings_model, allow_dangerous_deserialization=True)
    return None

def retrieve_context(query: str, k: int = 4) -> Tuple[str, List[Dict[str, Any]]]:
    """
    Searches FAISS for the top-k relevant chunks.
    Returns a formatted context string and the raw sources list with relevance scores.
    """
    db = load_vector_store()
    if not db:
        return "", []

    # FAISS has similarity_search_with_relevance_scores or similarity_search_with_score
    # In FAISS, smaller distance (L2) means higher similarity.
    results = db.similarity_search_with_score(query, k=k)
    
    context_parts = []
    sources = []
    
    for doc, score in results:
        # Convert L2 distance to a basic score (0 to 1 scale roughly, lower L2 distance is better)
        # Standard L2 distance can go above 1. We'll show the raw L2 distance converted to a similarity estimate.
        similarity = round(1.0 / (1.0 + float(score)), 3)
        source_name = doc.metadata.get("source", "Unknown")
        
        context_parts.append(f"[Source: {source_name}]\n{doc.page_content}")
        sources.append({
            "content": doc.page_content,
            "source": source_name,
            "score": similarity
        })
        
    formatted_context = "\n\n---\n\n".join(context_parts)
    return formatted_context, sources

def call_llm(
    prompt: str,
    provider: str,
    api_key: str = "",
    model_name: str = "",
    ollama_url: str = ""
) -> str:
    """
    Adapter to route prompts to different LLM providers using standard HTTP APIs
    or local offline model loading.
    """
    if provider == "hf_api":
        # Hugging Face Serverless Inference API
        model = model_name or "mistralai/Mistral-7B-Instruct-v0.3"
        url = f"https://api-inference.huggingface.co/models/{model}"
        headers = {}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        
        payload = {
            "inputs": f"<s>[INST] {prompt} [/INST]",
            "parameters": {
                "max_new_tokens": 512,
                "temperature": 0.2,
                "return_full_text": False
            }
        }
        
        try:
            response = httpx.post(url, json=payload, headers=headers, timeout=60.0)
            if response.status_code == 200:
                result = response.json()
                if isinstance(result, list) and len(result) > 0:
                    return result[0].get("generated_text", "").strip()
                elif isinstance(result, dict):
                    return result.get("generated_text", "").strip()
                return str(result)
            else:
                error_msg = f"Hugging Face API returned status {response.status_code}: {response.text}"
                print(error_msg)
                return f"Error: {error_msg}. Please check your HF token, model name, or api rate limits."
        except Exception as e:
            return f"Error calling Hugging Face API: {str(e)}"
            
    elif provider == "local_hf":
        # Local model inference (running offline on CPU)
        model = model_name or "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
        try:
            pipe = get_local_llm_pipeline(model)
            messages = [
                {"role": "system", "content": "You are a helpful knowledge assistant. Answer the user question based on the provided document context."},
                {"role": "user", "content": prompt}
            ]
            # Use tokenizer chat template if supported, or feed prompt directly
            res = pipe(prompt, max_new_tokens=512, temperature=0.2, clean_up_tokenization_spaces=True)
            output = res[0]["generated_text"]
            # Extract generated response after the prompt
            if output.startswith(prompt):
                output = output[len(prompt):]
            return output.strip()
        except Exception as e:
            return f"Error running local offline model: {str(e)}. Please ensure transformers and torch are fully configured."

    elif provider == "gemini":
        # Gemini API using standard REST endpoint (stable, lightweight, key-based)
        model = model_name or "gemini-1.5-flash"
        if not api_key:
            return "Error: Gemini API Key is required. Please add it in Settings."
            
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
        payload = {
            "contents": [{
                "parts": [{"text": prompt}]
            }],
            "generationConfig": {
                "temperature": 0.2,
                "maxOutputTokens": 800
            }
        }
        
        try:
            response = httpx.post(url, json=payload, timeout=60.0)
            if response.status_code == 200:
                res_data = response.json()
                try:
                    return res_data["candidates"][0]["content"]["parts"][0]["text"].strip()
                except (KeyError, IndexError):
                    return "Error parsing Gemini response: " + json.dumps(res_data)
            else:
                return f"Gemini API returned error {response.status_code}: {response.text}"
        except Exception as e:
            return f"Error calling Gemini API: {str(e)}"

    elif provider == "openai":
        # OpenAI Chat Completions API
        model = model_name or "gpt-4o-mini"
        if not api_key:
            return "Error: OpenAI API Key is required. Please add it in Settings."
            
        url = "https://api.openai.com/v1/chat/completions"
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/api-json" # standard fallback headers
        }
        headers = {
            "Authorization": f"Bearer {api_key}"
        }
        payload = {
            "model": model,
            "messages": [
                {"role": "system", "content": "You are a helpful personal assistant."},
                {"role": "user", "content": prompt}
            ],
            "temperature": 0.2,
            "max_tokens": 512
        }
        
        try:
            response = httpx.post(url, json=payload, headers=headers, timeout=60.0)
            if response.status_code == 200:
                res_data = response.json()
                return res_data["choices"][0]["message"]["content"].strip()
            else:
                return f"OpenAI API returned error {response.status_code}: {response.text}"
        except Exception as e:
            return f"Error calling OpenAI API: {str(e)}"

    elif provider == "ollama":
        # Local Ollama REST API
        model = model_name or "mistral"
        base_url = ollama_url or "http://localhost:11434"
        url = f"{base_url}/api/chat"
        payload = {
            "model": model,
            "messages": [
                {"role": "user", "content": prompt}
            ],
            "options": {
                "temperature": 0.2
            },
            "stream": False
        }
        
        try:
            response = httpx.post(url, json=payload, timeout=60.0)
            if response.status_code == 200:
                res_data = response.json()
                return res_data["message"]["content"].strip()
            else:
                return f"Ollama returned error {response.status_code}: {response.text}. Is Ollama running on {base_url}?"
        except Exception as e:
            return f"Error contacting Ollama on {base_url}: {str(e)}. Make sure Ollama is installed and active."
            
    else:
        return f"Unknown LLM provider: {provider}"

def query_knowledge_base(
    query: str,
    provider: str = "hf_api",
    api_key: str = "",
    model_name: str = "",
    ollama_url: str = ""
) -> Dict[str, Any]:
    """
    Executes the full RAG pipeline:
    1. Retrieve relevant contexts matching the query from the FAISS database.
    2. Format context into the instructions prompt.
    3. Generate the response using the requested LLM provider.
    """
    # Retrieve context chunks
    context, sources = retrieve_context(query, k=4)
    
    if not context:
        return {
            "query": query,
            "answer": "No documents have been uploaded or parsed yet. Please upload files in the sidebar first.",
            "sources": []
        }
        
    # Construct RAG Prompt
    prompt = (
        "You are a professional Personal Knowledge Assistant. Use the following context retrieved from "
        "the user's uploaded documents to answer their question. If the answer cannot be found in the "
        "provided context, clearly state that the information was not found in the documents.\n\n"
        "=== RETRIEVED DOCUMENT CONTEXT ===\n"
        f"{context}\n"
        "====================================\n\n"
        f"Question: {query}\n\n"
        "Helpful, accurate, and concise Answer:"
    )
    
    # Call the LLM provider
    answer = call_llm(
        prompt=prompt,
        provider=provider,
        api_key=api_key,
        model_name=model_name,
        ollama_url=ollama_url
    )
    
    return {
        "query": query,
        "answer": answer,
        "sources": sources
    }
