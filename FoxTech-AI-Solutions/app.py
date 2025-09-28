import streamlit as st
from src.utils.logger_setup import app_logger
from src.utils.chroma_helpers import load_vector_store
from src.core.rag_pipeline import get_rag_llm, create_rag_chain, execute_rag_query, format_sources
from langchain.memory import ConversationBufferMemory

st.set_page_config(page_title="ADLM-2025 Chat", page_icon="🔬", layout="wide")

st.title("🔬 ADLM-2025 RAG Chatbot")
st.markdown("Ask questions about the documents provided for the data challenge. This chatbot uses a fully open-source stack.")

@st.cache_resource
def load_system():
    """Load the vector store and LLM on startup and cache them."""
    app_logger.info("Loading system resources...")
    vector_store = load_vector_store()
    if vector_store is None:
        return None, None
    llm = get_rag_llm()
    app_logger.info("System resources loaded.")
    return vector_store, llm

vector_store, llm = load_system()

if vector_store is None or llm is None:
    st.error("Failed to load the vector store or the LLM. Please check the logs. Make sure the vector store was created and Ollama is running.")
else:
    # Initialize session state for chat history and memory
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "memory" not in st.session_state:
        # --- THIS IS THE FIX ---
        # Explicitly set the output_key for the memory here as well.
        st.session_state.memory = ConversationBufferMemory(
            memory_key="chat_history", 
            return_messages=True, 
            output_key='answer'
        )
    if "rag_chain" not in st.session_state:
        st.session_state.rag_chain = create_rag_chain(llm, vector_store, st.session_state.memory)
    
    # Display chat messages from history
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # React to user input
    if prompt := st.chat_input("Ask a question about the lab documents..."):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                chat_history = [(msg["role"], msg["content"]) for msg in st.session_state.messages]
                response = execute_rag_query(st.session_state.rag_chain, prompt, chat_history)
                
                answer = response.get("answer", "No answer found.")
                sources = format_sources(response.get("source_documents", []))
                full_response = answer + sources
                
                st.markdown(full_response)
        
        st.session_state.messages.append({"role": "assistant", "content": full_response})