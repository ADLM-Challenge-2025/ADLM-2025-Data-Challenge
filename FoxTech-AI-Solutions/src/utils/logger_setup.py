import logging
import sys
import os
from src.config import LOG_LEVEL, APP_ROOT_DIR

# Create a 'logs' directory in the project root if it doesn't exist
LOGS_DIR = os.path.join(APP_ROOT_DIR, "logs")
if not os.path.exists(LOGS_DIR):
    os.makedirs(LOGS_DIR)

def setup_app_logger(name="adlm_app", log_file: str | None = None):
    """
    Configures and returns a logger instance for local logging.
    - Logs to the console.
    - If a log_file name is provided, it also logs to that file inside the 'logs' directory.
    """
    logger = logging.getLogger(name)

    # Prevent duplicate handlers from being added on re-runs (especially in Streamlit)
    if logger.hasHandlers():
        logger.handlers.clear()

    logger.setLevel(LOG_LEVEL)
    formatter = logging.Formatter(
        "%(asctime)s - %(name)s - %(levelname)s - [%(filename)s:%(lineno)d] - %(message)s"
    )

    # --- Console Handler ---
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    # --- File Handler (Optional) ---
    if log_file:
        file_path = os.path.join(LOGS_DIR, log_file)
        # Use 'a' for append mode so logs are not overwritten on each run
        file_handler = logging.FileHandler(file_path, mode='a')
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger

# --- THIS IS THE FIX ---
# Create a default, shared logger instance for the application.
app_logger = setup_app_logger(name="adlm_app_console")