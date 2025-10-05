# --- Filename: app.py ---

import streamlit as st
from src.utils.logger_setup import app_logger
from src.utils.chroma_helpers import load_vector_store
from src.utils.ui_helpers import display_sources_in_expander
from src.core.rag_pipeline import get_rag_llm, create_rag_chain, execute_rag_pipeline
from langchain.memory import ConversationBufferMemory

# --- 1. Page Configuration ---
st.set_page_config(page_title="ADLM-2025 RAG Chatbot", page_icon="🔬", layout="centered")

# --- 2. Custom CSS for a Professional Chat UI ---
st.markdown("""
    <style>
        .main .block-container { padding-bottom: 8rem; }
        div[data-testid="stChatInput"] {
            position: fixed;
            bottom: 0;
            width: 100%;
            max-width: 740px;
            padding: 1rem;
            background-color: #0E1117;
            border-top: 1px solid rgba(255, 255, 255, 0.2);
            z-index: 100;
        }
    </style>
""", unsafe_allow_html=True)

# --- 3. System Loading ---
@st.cache_resource
def load_system():
    app_logger.info("Loading system resources...")
    vector_store = load_vector_store()
    if vector_store is None: return None, None
    llm = get_rag_llm()
    app_logger.info("System resources loaded successfully.")
    return vector_store, llm

vector_store, llm = load_system()

# --- 4. Session State Initialization ---
def initialize_session_state():
    if "memory" not in st.session_state:
        st.session_state.memory = ConversationBufferMemory(memory_key="chat_history", return_messages=True, output_key='answer')
    if "rag_chain" not in st.session_state and vector_store and llm:
        st.session_state.rag_chain = create_rag_chain(llm, vector_store, st.session_state.memory)
    if "messages" not in st.session_state:
        st.session_state.messages = []

initialize_session_state()

# --- 5. Main UI Logic ---
st.title("🔬 ADLM-2025 RAG Chatbot")

# Display the entire chat history from the session state.
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message["role"] == "assistant" and message.get("sources"):
            display_sources_in_expander(message["sources"])

# Main interaction block.
if prompt := st.chat_input("Ask a question about your documents..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        full_response, sources, is_grounded = "", [], False

        # Use st.status for temporary feedback, but render final content OUTSIDE of it.
        with st.status("Thinking...", expanded=True) as status_box:
            response_placeholder = st.empty()
            try:
                generator = execute_rag_pipeline(st.session_state.rag_chain, prompt)
                for result in generator:
                    if "status" in result:
                        status_box.update(label=result["status"])
                    elif "source_documents" in result:
                        sources = result["source_documents"]
                    elif "answer_token" in result:
                        full_response += result["answer_token"]
                        response_placeholder.markdown(full_response + "▌")
                    elif "final_answer" in result:
                        full_response = result["final_answer"]
                        is_grounded = result.get("is_grounded", False)
                status_box.update(label="Answer generated!", state="complete", expanded=False)
            except Exception as e:
                app_logger.error(f"Error during RAG execution: {e}", exc_info=True)
                full_response = "An error occurred. Please check the logs."
                status_box.update(label="Error", state="error")
        
        # Render the final content OUTSIDE the status box to ensure it persists.
        response_placeholder.markdown(full_response)
        
        # The frontend now decides what to do based on the backend's check.
        if sources and is_grounded:
            display_sources_in_expander(sources)
        elif sources and not is_grounded:
            # Optionally, inform the user if sources were found but not used.
            st.warning("Sources were found, but the answer could not be fully verified against them.")

    # Add the final, complete message to the session state.
    st.session_state.messages.append({
        "role": "assistant",
        "content": full_response,
        "sources": sources if is_grounded else [] # Only save sources if grounded
    })

if not all([vector_store, llm]):
    st.error("🔴 **System Failure:** Please check logs and ensure Ollama is running.")