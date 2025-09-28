import os
from langchain_chroma import Chroma
from src.utils.embedding_services import get_local_embeddings
from src.utils.logger_setup import app_logger
from src.config import VECTOR_STORE_PATH, VECTOR_DB_NAME

def load_vector_store() -> Chroma | None:
    """
    Loads the ChromaDB vector store from the configured path.
    """
    # Construct the full path to the specific database directory
    db_path = os.path.join(VECTOR_STORE_PATH, VECTOR_DB_NAME)
    
    app_logger.info(f"Attempting to load vector store from: {db_path}")

    if not os.path.exists(db_path):
        app_logger.error(f"Vector store path does not exist: {db_path}")
        return None
    
    try:
        embedding_function = get_local_embeddings()
        vector_store = Chroma(
            persist_directory=db_path,
            embedding_function=embedding_function
        )
        app_logger.info("Successfully loaded vector store.")
        return vector_store
    except Exception as e:
        app_logger.error(f"Failed to load vector store: {e}", exc_info=True)
        return None