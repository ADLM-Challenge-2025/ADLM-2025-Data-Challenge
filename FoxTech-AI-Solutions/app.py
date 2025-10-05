# --- Filename: app.py ---

import streamlit as st
from src.utils.logger_setup import app_logger
from src.utils.chroma_helpers import load_vector_store
from src.utils.ui_helpers import display_sources
from src.core.rag_pipeline import get_rag_llm, create_rag_chain, execute_rag_pipeline
from langchain.memory import ConversationBufferMemory

# --- 1. Page Configuration ---
st.set_page_config(
    page_title="ADLM-2025 Document Chat",
    page_icon="🔬",
    layout="wide"
)

# --- 2. System Loading and Caching ---
@st.cache_resource
def load_system():
    """Loads and caches the main components of the RAG system."""
    app_logger.info("Loading system resources...")
    vector_store = load_vector_store()
    if vector_store is None:
        return None, None
    llm = get_rag_llm()
    app_logger.info("System resources loaded successfully.")
    return vector_store, llm

vector_store, llm = load_system()

# --- 3. Initialize Session State ---
def initialize_session_state():
    """Initializes the session state variables if they don't exist."""
    if "memory" not in st.session_state:
        st.session_state.memory = ConversationBufferMemory(
            memory_key="chat_history", return_messages=True, output_key='answer'
        )
    if "rag_chain" not in st.session_state and vector_store and llm:
        st.session_state.rag_chain = create_rag_chain(llm, vector_store, st.session_state.memory)
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "current_sources" not in st.session_state:
        st.session_state.current_sources = []

initialize_session_state()

# --- 4. Main UI Layout ---
st.title("🔬 ADLM-2025 RAG Chatbot")
st.markdown("Welcome! Ask questions about your laboratory documents. This tool uses a retrieval-augmented generation pipeline to provide answers grounded in your data.")

# Create a two-column layout: Chat on the left, Sources on the right
col1, col2 = st.columns([2, 1.2])

with col1:
    # --- 5. Display Chat History ---
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # --- 6. Handle User Input and RAG Execution ---
    if prompt := st.chat_input("Ask a question about your documents..."):
        # Add user message to chat history
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        # Execute RAG pipeline and display assistant response
        with st.chat_message("assistant"):
            # Use a placeholder for the streaming response
            response_placeholder = st.empty()
            full_response = ""
            sources = []

            chat_history = [(msg["role"], msg["content"]) for msg in st.session_state.messages]
            
            try:
                # Use the new generator function
                response_generator = execute_rag_pipeline(st.session_state.rag_chain, prompt, chat_history)
                
                # Process the generator output
                for result in response_generator:
                    if "source_documents" in result:
                        # First yield contains the sources
                        sources = result["source_documents"]
                        st.session_state.current_sources = sources
                    elif "answer_token" in result:
                        # Subsequent yields are answer tokens
                        full_response += result["answer_token"]
                        response_placeholder.markdown(full_response + "▌") # Add a cursor effect
                    elif "final_answer" in result:
                        # Last yield contains final answer and validation
                        full_response = result["final_answer"]
                        if not result.get("is_grounded", False):
                            st.session_state.current_sources = [] # Clear sources if not grounded
                    elif "answer" in result:
                        # Handle cases where a direct answer is given (e.g., no docs found)
                        full_response = result["answer"]
                        st.session_state.current_sources = []

                response_placeholder.markdown(full_response)

            except Exception as e:
                app_logger.error(f"Failed to get RAG response: {e}", exc_info=True)
                full_response = "An error occurred. Please check the logs and try again."
                response_placeholder.markdown(full_response)

        # Add the complete assistant message to chat history
        st.session_state.messages.append({"role": "assistant", "content": full_response})
        
        # Add a visual separator for feedback
        st.markdown("---")
        feedback_cols = st.columns([1, 1, 8])
        with feedback_cols[0]:
            st.button("👍", key=f"thumbs_up_{len(st.session_state.messages)}")
        with feedback_cols[1]:
            st.button("👎", key=f"thumbs_down_{len(st.session_state.messages)}")
        
        # Rerun to update the source display on the right
        st.rerun()


with col2:
    # --- 7. Display Source Documents ---
    if st.session_state.current_sources:
        display_sources(st.session_state.current_sources)
    else:
        st.info("Source documents for the latest answer will appear here.")


# --- 8. Handle System Loading Failure ---
if not all([vector_store, llm]):
    st.error("🔴 **System Failure:** Failed to load core components. Please check the following:")
    st.markdown("""
    - Ensure the vector store has been created successfully (`python data_preprocessing/create_vector_store.py`).
    - Verify that the Ollama service is running in your terminal.
    - Check the application logs for detailed error messages.
    """)