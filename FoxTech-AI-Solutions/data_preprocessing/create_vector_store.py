import argparse
import os
import shutil
import sys
from typing import List

from langchain_community.document_loaders import PyPDFDirectoryLoader, Docx2txtLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langchain_chroma import Chroma

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.utils.embedding_services import get_local_embeddings
from src.utils.logger_setup import setup_app_logger
from src.config import SOURCE_DOCS_PATH, VECTOR_STORE_PATH, VECTOR_DB_NAME

script_logger = setup_app_logger(name="create_vector_store_script", log_file="vector_store_creation.log")

def load_all_docs_recursively(folder_path: str) -> List[Document]:
    script_logger.info(f"Loading documents recursively from: {folder_path}")
    if not os.path.isdir(folder_path):
        script_logger.error(f"Source folder path does not exist: {folder_path}")
        return []
    
    documents = []
    # Load PDFs
    try:
        pdf_loader = PyPDFDirectoryLoader(folder_path, recursive=True, silent_errors=True)
        loaded_pdfs = pdf_loader.load()
        if loaded_pdfs:
            documents.extend(loaded_pdfs)
            script_logger.info(f"Loaded {len(loaded_pdfs)} PDF pages.")
    except Exception as e:
        script_logger.error(f"Error loading PDFs: {e}", exc_info=True)

    # Load DOCX
    docx_count = 0
    for root, _, files in os.walk(folder_path):
        for file_name in files:
            if file_name.lower().endswith(".docx"):
                file_path = os.path.join(root, file_name)
                try:
                    docx_loader = Docx2txtLoader(file_path)
                    documents.extend(docx_loader.load())
                    docx_count +=1
                except Exception as e_docx:
                    script_logger.error(f"Error loading DOCX file {file_path}: {e_docx}", exc_info=True)
    if docx_count > 0:
        script_logger.info(f"Loaded {docx_count} DOCX documents.")

    return documents

def split_docs_into_chunks(documents: List[Document]) -> List[Document]:
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        length_function=len,
        is_separator_regex=False,
    )
    chunks = text_splitter.split_documents(documents)
    script_logger.info(f"Split {len(documents)} documents into {len(chunks)} chunks.")
    return chunks

def calculate_and_assign_chunk_ids(chunks: List[Document]) -> List[Document]:
    # Sort chunks by source and page to ensure consistent ID assignment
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
        
        chunk_id = f"{current_page_id}:chunk_{current_chunk_index}"
        chunk.metadata["id"] = chunk_id
    return chunks

def add_chunks_to_chroma_in_batches(chunks_with_ids: List[Document], persist_path: str, embedding_func):
    """
    Adds document chunks to ChromaDB in batches to manage memory for large datasets.
    """
    db = Chroma(persist_directory=persist_path, embedding_function=embedding_func)
    
    existing_items = db.get(include=[])
    existing_ids = set(existing_items.get("ids", []))
    script_logger.info(f"Found {len(existing_ids)} existing document IDs in the database.")
    
    new_chunks_to_add = [chunk for chunk in chunks_with_ids if chunk.metadata["id"] not in existing_ids]
    
    if new_chunks_to_add:
        new_chunk_ids = [chunk.metadata["id"] for chunk in new_chunks_to_add]
        
        # --- Your robust batching logic is restored here ---
        batch_size = 4000
        total_batches = (len(new_chunks_to_add) - 1) // batch_size + 1
        
        script_logger.info(f"Adding {len(new_chunks_to_add)} new chunks in {total_batches} batches of up to {batch_size} chunks each...")

        for i in range(0, len(new_chunks_to_add), batch_size):
            batch_docs = new_chunks_to_add[i:i + batch_size]
            batch_ids = new_chunk_ids[i:i + batch_size]
            
            current_batch_num = (i // batch_size) + 1
            script_logger.info(f"Processing batch {current_batch_num}/{total_batches}...")
            
            db.add_documents(documents=batch_docs, ids=batch_ids)
        
        script_logger.info("Successfully added all new chunks to the vector store.")
    else:
        script_logger.info("No new unique chunks to add. The vector store is already up-to-date.")


def main():
    parser = argparse.ArgumentParser(description="Create/update the Chroma vector store.")
    parser.add_argument("--reset", action="store_true", help="Delete the existing vector store before processing.")
    args = parser.parse_args()

    db_output_path = os.path.join(VECTOR_STORE_PATH, VECTOR_DB_NAME)

    if args.reset and os.path.exists(db_output_path):
        script_logger.info(f"Reset flag is set. Deleting database at: {db_output_path}")
        shutil.rmtree(db_output_path)
    
    if not os.path.exists(db_output_path):
        os.makedirs(db_output_path, exist_ok=True)

    documents = load_all_docs_recursively(SOURCE_DOCS_PATH)
    if not documents:
        script_logger.warning("No documents found. Halting process.")
        return
        
    chunks = split_docs_into_chunks(documents)
    chunks_with_ids = calculate_and_assign_chunk_ids(chunks)
    
    embedding_function = get_local_embeddings()
    add_chunks_to_chroma_in_batches(chunks_with_ids, db_output_path, embedding_function)
    
    script_logger.info("Vector store creation process finished.")

if __name__ == "__main__":
    main()