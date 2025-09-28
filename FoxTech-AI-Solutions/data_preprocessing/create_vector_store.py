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
from src.config import SOURCE_DOCS_PATH, VECTOR_STORE_PATH

script_logger = setup_app_logger(name="create_vector_store_script")

KNOWLEDGE_BASE_DEFINITIONS = [
    {
        "db_name": "adlm_vectordb",
        "source_path": SOURCE_DOCS_PATH
    }
]

def load_docs_from_folder_recursive(folder_path: str) -> List[Document]:
    documents = []
    script_logger.info(f"Loading documents recursively from: {folder_path}")
    if not os.path.isdir(folder_path):
        script_logger.error(f"Source folder path does not exist: {folder_path}")
        return documents
    try:
        pdf_loader = PyPDFDirectoryLoader(folder_path, recursive=True, silent_errors=True)
        loaded_pdfs = pdf_loader.load()
        if loaded_pdfs:
            documents.extend(loaded_pdfs)
            script_logger.info(f"Loaded {len(loaded_pdfs)} PDF pages.")
    except Exception as e:
        script_logger.error(f"Error loading PDFs from {folder_path}: {e}", exc_info=True)
    docx_count = 0
    try:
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
    except Exception as e_walk:
        script_logger.error(f"Error walking directory {folder_path}: {e_walk}", exc_info=True)
    if not documents:
        script_logger.warning(f"No documents successfully loaded from {folder_path}.")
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

def add_chunks_to_chroma(chunks_with_ids: List[Document], chroma_persist_path: str, embedding_func):
    db = Chroma(
        persist_directory=chroma_persist_path,
        embedding_function=embedding_func
    )
    existing_items = db.get(include=[])
    existing_ids = set(existing_items["ids"])
    script_logger.info(f"Found {len(existing_ids)} existing document IDs.")
    
    new_chunks_to_add = []
    new_chunk_ids = []
    for chunk in chunks_with_ids:
        if chunk.metadata["id"] not in existing_ids:
            new_chunks_to_add.append(chunk)
            new_chunk_ids.append(chunk.metadata["id"])

    if new_chunks_to_add:
        batch_size = 4000
        total_batches = (len(new_chunks_to_add) - 1) // batch_size + 1
        
        script_logger.info(f"Adding {len(new_chunks_to_add)} new chunks in {total_batches} batches of {batch_size}...")

        for i in range(0, len(new_chunks_to_add), batch_size):
            batch_docs = new_chunks_to_add[i:i + batch_size]
            batch_ids = new_chunk_ids[i:i + batch_size]
            
            current_batch_num = (i // batch_size) + 1
            script_logger.info(f"Processing batch {current_batch_num}/{total_batches}...")
            
            db.add_documents(documents=batch_docs, ids=batch_ids)
        
        script_logger.info("Successfully added all new chunks.")
    else:
        script_logger.info("No new unique chunks to add.")

def clear_vector_store_path(path_to_clear: str):
    if os.path.exists(path_to_clear):
        script_logger.info(f"Clearing database at: {path_to_clear}")
        shutil.rmtree(path_to_clear)

def main():
    parser = argparse.ArgumentParser(description="Create/update Chroma vector stores.")
    parser.add_argument("--reset", action="store_true", help="Reset existing vector stores.")
    args = parser.parse_args()

    if args.reset:
        clear_vector_store_path(VECTOR_STORE_PATH)
    
    db_output_path = os.path.join(VECTOR_STORE_PATH, KNOWLEDGE_BASE_DEFINITIONS[0]["db_name"])

    if not os.path.exists(db_output_path):
        os.makedirs(db_output_path, exist_ok=True)

    embedding_function = get_local_embeddings()

    for kb_def in KNOWLEDGE_BASE_DEFINITIONS:
        script_logger.info(f"Processing for DB: '{kb_def['db_name']}'")
        
        documents = load_docs_from_folder_recursive(kb_def["source_path"])
        if not documents:
            script_logger.warning(f"No documents found. Skipping DB creation.")
            continue
        
        chunks = split_docs_into_chunks(documents)
        
        # --- THIS IS THE FIX ---
        # Sort chunks by source and page number before assigning IDs
        chunks.sort(key=lambda x: (x.metadata.get("source", ""), x.metadata.get("page", 0)))
        
        chunks_with_ids = calculate_and_assign_chunk_ids(chunks)
        
        add_chunks_to_chroma(chunks_with_ids, db_output_path, embedding_function)
    
    script_logger.info("Vector store creation process finished.")

if __name__ == "__main__":
    main()