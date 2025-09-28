import os
from dotenv import load_dotenv

# Load .env file for local development.
load_dotenv()

# --- Paths ---
# Assumes this config.py is in 'ADLM-2025-DATA-CHALLENGE/src/'
APP_ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Path to the root data directory containing all documents.
SOURCE_DOCS_PATH = os.path.join(APP_ROOT_DIR, "data")

# Path to the base directory where vector stores are saved.
VECTOR_STORE_PATH = os.path.join(APP_ROOT_DIR, "vector_store")

# The specific name of the database directory inside the VECTOR_STORE_PATH.
VECTOR_DB_NAME = "adlm_vectordb"

# --- Models ---
# Using a free, open-source sentence-transformer model for embeddings.
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"

# Name of the locally-run LLM to use for chat, served via Ollama.
# Ensure you have run 'ollama pull llama3' in your terminal.
LOCAL_CHAT_MODEL = "llama3"

# --- Logging ---
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").upper()