# --- Filename: src/utils/feedback_logger.py ---

import logging
import os
from typing import List, Optional
from langchain_core.documents import Document
from src.config import APP_ROOT_DIR

def setup_feedback_logger():
    """
    Configures and returns a logger instance specifically for user feedback.
    
    This logger writes to a 'user_interactions.log' file in a simple, readable format
    without the detailed technical metadata of the main app logger.
    """
    log_dir = os.path.join(APP_ROOT_DIR, "logs")
    if not os.path.exists(log_dir):
        os.makedirs(log_dir)

    logger = logging.getLogger("user_feedback")
    
    # Prevent duplicate handlers from being added on multiple runs
    if logger.hasHandlers():
        logger.handlers.clear()
        
    logger.setLevel(logging.INFO)
    
    # Use a simple formatter for clean, readable logs
    formatter = logging.Formatter(
        "%(asctime)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )
    
    file_handler = logging.FileHandler(os.path.join(log_dir, "user_interactions.log"), mode='a')
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    
    return logger

def _format_sources_for_log(sources: List[Document]) -> str:
    """Converts a list of Document objects into a clean string of filenames."""
    if not sources:
        return "[]"
    # Create a sorted list of unique source filenames
    unique_sources = sorted(list({os.path.basename(doc.metadata.get("source", "Unknown")) for doc in sources}))
    return str(unique_sources)

def log_interaction(question: str, answer: str, sources: List[Document], feedback: str):
    """
    Logs a single user-bot interaction to the feedback log file.

    Args:
        question (str): The user's question.
        answer (str): The model's generated answer.
        sources (List[Document]): The source documents used.
        feedback (str): The user's feedback ('like' or 'dislike').
    """
    feedback_logger = setup_feedback_logger()
    
    # Sanitize inputs to prevent issues with newlines in the log
    clean_question = " ".join(question.split())
    clean_answer = " ".join(answer.split())
    
    # Determine the validation status string for the log
    if is_refusal is None:
        validation_status = "UNKNOWN"
    else:
        validation_status = "REFUSAL" if is_refusal else "ANSWERED"
    
    log_message = (
        "---\n"
        f"INTERACTION:\n"
        f"  - QUESTION: \"{clean_question}\"\n"
        f"  - RESPONSE: \"{clean_answer}\"\n"
        f"  - SOURCES: {_format_sources_for_log(sources)}\n"
        f"  - VALIDATION: {validation_status}\n"
        f"  - FEEDBACK: {feedback.upper()}\n"
        "---"
    )
    
    feedback_logger.info(log_message)