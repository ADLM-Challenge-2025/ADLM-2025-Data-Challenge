import argparse
import os
import shutil
import sys
import hashlib
from typing import List

from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langchain_chroma import Chroma

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.utils.embedding_services import get_local_embeddings
from src.utils.logger_setup import setup_app_logger
from src.config import SOURCE_DOCS_PATH, VECTOR_STORE_PATH, VECTOR_DB_NAME

script_logger = setup_app_logger(
    name="create_vector_store_script",
    log_file="vector_store_creation.log"
)


def normalize_text(text: str) -> str:
    """Clean and normalize text to improve embedding quality."""
    text = text.replace("\n", " ").replace("\r", " ")
    text = " ".join(text.split())
    return text


def load_all_pdfs(folder_path: str) -> List[Document]:
    """Load PDF documents recursively from the folder and normalize text."""
    script_logger.info(f"Loading PDF documents recursively from: {folder_path}")
    if not os.path.isdir(folder_path):
        script_logger.error(f"Source folder path does not exist: {folder_path}")
        return []

    documents = []
    try:
        pdf_loader = PyPDFDirectoryLoader(
            folder_path,
            recursive=True,
            silent_errors=True
        )
        loaded_docs = pdf_loader.load()

        # Filter out blank pages
        filtered_docs = []
        for doc in loaded_docs:
            doc.page_content = normalize_text(doc.page_content)
            if len(doc.page_content.strip()) > 20:  # remove mostly empty pages
                filtered_docs.append(doc)

        documents.extend(filtered_docs)
        script_logger.info(f"Loaded {len(filtered_docs)} PDF pages after filtering blank pages.")
    except Exception as e:
        script_logger.error(f"Error loading PDFs: {e}", exc_info=True)

    return documents


def split_docs_into_chunks(documents: List[Document]) -> List[Document]:
    """Split documents into semantically meaningful chunks for embedding."""
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        length_function=len,
        is_separator_regex=True,
        separators=["\n\n", "\n", ".", "?", "!"]
    )

    chunks = text_splitter.split_documents(documents)
    # Filter very short chunks to reduce noise
    chunks = [chunk for chunk in chunks if len(chunk.page_content.strip()) > 50]
    script_logger.info(f"Split {len(documents)} documents into {len(chunks)} chunks.")
    return chunks


def generate_chunk_id(source: str, page_number: int, chunk_index: int, content: str) -> str:
    """Generate a deterministic chunk ID including a content hash for deduplication."""
    content_hash = hashlib.sha256(content.encode("utf-8")).hexdigest()[:8]
    return f"{os.path.basename(source)}:page_{page_number}:chunk_{chunk_index}:{content_hash}"


def assign_chunk_ids(chunks: List[Document]) -> List[Document]:
    """Assign unique IDs to each chunk for Chroma."""
    # Sort by source and page to maintain consistent ordering
    chunks.sort(key=lambda x: (x.metadata.get("source", ""), x.metadata.get("page", 0)))

    last_page_id = None
    current_chunk_index = 0
    for chunk in chunks:
        source = chunk.metadata.get("source", "unknown_source")
        page_number = chunk.metadata.get("page", 0)
        current_page_id = f"{os.path.basename(source)}:page_{page_number}"

        if current_page_id == last_page_id:
            current_chunk_index += 1
        else:
            current_chunk_index = 0
            last_page_id = current_page_id

        chunk_id = generate_chunk_id(source, page_number, current_chunk_index, chunk.page_content)
        chunk.metadata["id"] = chunk_id

    return chunks


def add_chunks_to_chroma_in_batches(chunks_with_ids: List[Document], persist_path: str, embedding_func):
    """Add document chunks to ChromaDB in batches."""
    db = Chroma(persist_directory=persist_path, embedding_function=embedding_func)
    existing_items = db.get(include=[])
    existing_ids = set(existing_items.get("ids", []))
    script_logger.info(f"Found {len(existing_ids)} existing chunks in the vector store.")

    # Only add new chunks
    new_chunks = [chunk for chunk in chunks_with_ids if chunk.metadata["id"] not in existing_ids]
    script_logger.info(f"{len(new_chunks)} new chunks to embed and add.")

    batch_size = 2000
    total_batches = (len(new_chunks) - 1) // batch_size + 1

    for i in range(0, len(new_chunks), batch_size):
        batch_docs = new_chunks[i:i + batch_size]
        batch_ids = [chunk.metadata["id"] for chunk in batch_docs]

        current_batch_num = (i // batch_size) + 1
        script_logger.info(f"Processing batch {current_batch_num}/{total_batches}...")
        db.add_documents(documents=batch_docs, ids=batch_ids)

    if not new_chunks:
        script_logger.info("No new chunks to add; vector store is already up-to-date.")
    else:
        script_logger.info("All new chunks successfully added to the vector store.")


def main():
    parser = argparse.ArgumentParser(description="Create/update the Chroma vector store.")
    parser.add_argument("--reset", action="store_true", help="Delete existing vector store before processing.")
    args = parser.parse_args()

    db_output_path = os.path.join(VECTOR_STORE_PATH, VECTOR_DB_NAME)
    if args.reset and os.path.exists(db_output_path):
        script_logger.info(f"Reset flag detected. Deleting existing database at: {db_output_path}")
        shutil.rmtree(db_output_path)

    os.makedirs(db_output_path, exist_ok=True)

    # Load and process PDFs
    documents = load_all_pdfs(SOURCE_DOCS_PATH)
    if not documents:
        script_logger.warning("No documents found. Halting process.")
        return

    chunks = split_docs_into_chunks(documents)
    chunks_with_ids = assign_chunk_ids(chunks)

    embedding_function = get_local_embeddings()
    add_chunks_to_chroma_in_batches(chunks_with_ids, db_output_path, embedding_function)

    script_logger.info("Vector store creation process finished successfully.")


if __name__ == "__main__":
    main()