from langchain_community.embeddings import HuggingFaceEmbeddings
from src.config import EMBEDDING_MODEL_NAME

def get_local_embeddings():
    """Initializes and returns the open-source embedding function."""
    
    cache_folder = ".cache/huggingface_models"
    model_kwargs = {'device': 'cpu'}
    encode_kwargs = {'normalize_embeddings': False}

    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL_NAME,
        cache_folder=cache_folder,
        model_kwargs=model_kwargs,
        encode_kwargs=encode_kwargs
    )