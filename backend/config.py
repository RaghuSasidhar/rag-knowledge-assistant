# backend/config.py
import os

# Application Directories
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
UPLOAD_DIR = os.path.join(BASE_DIR, "uploads")
INDEX_DIR = os.path.join(BASE_DIR, "faiss_index")

# Ensure required directories exist
os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(INDEX_DIR, exist_ok=True)

# Default Local Embedding Model (Runs on CPU, ~150MB, fast and high quality)
EMBEDDING_MODEL = "all-MiniLM-L6-v2"

# Supported LLM Providers
PROVIDERS = {
    "hf_api": "Hugging Face Inference API (Mistral/LLaMA - Free)",
    "local_hf": "Local Hugging Face Model (Offline CPU - Qwen/TinyLlama)",
    "gemini": "Google Gemini API",
    "openai": "OpenAI API",
    "ollama": "Local Ollama Instance (Offline)"
}

# Default settings
DEFAULT_PROVIDER = "hf_api"
DEFAULT_HF_MODEL = "mistralai/Mistral-7B-Instruct-v0.3"
DEFAULT_LOCAL_MODEL = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
DEFAULT_GEMINI_MODEL = "gemini-1.5-flash"
DEFAULT_OPENAI_MODEL = "gpt-4o-mini"
DEFAULT_OLLAMA_MODEL = "mistral"
DEFAULT_OLLAMA_URL = "http://localhost:11434"
