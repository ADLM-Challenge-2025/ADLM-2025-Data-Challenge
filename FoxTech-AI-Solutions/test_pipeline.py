import sys
import os
from langchain.memory import ConversationBufferMemory

# Add the project root to the Python path to allow imports from 'src'
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__))))

from src.utils.logger_setup import setup_app_logger
from src.utils.chroma_helpers import load_vector_store
from src.core.rag_pipeline import get_rag_llm, create_rag_chain, validate_answer_and_sources

# --- Main Test Execution ---
if __name__ == "__main__":
    logger = setup_app_logger("pipeline_test")
    
    logger.info("--- STARTING RAG PIPELINE BACKEND TEST ---")

    # 1. Load the Vector Store
    logger.info("Step 1: Loading the vector store...")
    vector_store = load_vector_store()
    if not vector_store:
        logger.error("Test Failed: Could not load the vector store. Exiting.")
        sys.exit(1)
    logger.info("Step 1: Successfully loaded vector store.")

    # 2. Initialize the LLM
    logger.info("Step 2: Initializing the local LLM via Ollama...")
    try:
        llm = get_rag_llm()
        llm.invoke("Hello!") 
        logger.info("Step 2: Successfully connected to the LLM.")
    except Exception as e:
        logger.error(f"Test Failed: Could not connect to the Ollama LLM. Error: {e}")
        sys.exit(1)

    # 3. Create the RAG Chain
    logger.info("Step 3: Creating the Conversational RAG chain...")
    

    # Explicitly tell the memory which key from the chain's output contains the AI's response.
    memory = ConversationBufferMemory(
        memory_key="chat_history", 
        return_messages=True, 
        output_key='answer'
    )
    rag_chain = create_rag_chain(llm, vector_store, memory)
    logger.info("Step 3: RAG chain created successfully.")

    # 4. Execute a Test Query
    test_question = "What are the safety precautions for handling hazardous materials in a lab?"
    
    logger.info(f"Step 4: Executing a test query: '{test_question}'")
    
    # Use the new validation function
    response = validate_answer_and_sources(rag_chain, test_question, [])
    
    # 5. Print and Analyze the Results
    logger.info("Step 5: Analyzing the response...")
    
    print("\n" + "="*50)
    print("                RAG PIPELINE TEST RESULTS")
    print("="*50 + "\n")
    
    print("✅ GENERATED ANSWER:")
    print(response.get("answer", "No answer found."))
    print("\n" + "-"*50 + "\n")
    
    print("✅ RETRIEVED SOURCE DOCUMENTS (Top 5):")
    source_documents = response.get("source_documents", [])
    if source_documents:
        for i, doc in enumerate(source_documents):
            source_file = doc.metadata.get("source", "Unknown Source")
            print(f"  [{i+1}] Source: {os.path.basename(source_file)}")
            
            snippet = doc.page_content[:150]
            cleaned_snippet = snippet.strip().replace("\n", " ")
            print(f"      Content Snippet: \"{cleaned_snippet}...\"")
    else:
        # This block should now be executed for this test case
        print("  No source documents are shown because the question could not be answered from the context.")
        
    print("\n" + "="*50)
    logger.info("--- TEST COMPLETE ---")