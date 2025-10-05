# --- Filename: app.py ---

import streamlit as st
from src.utils.logger_setup import app_logger
from src.utils.chroma_helpers import load_vector_store
from src.utils.ui_helpers import display_sources_in_expander
from src.core.rag_pipeline import get_rag_llm, create_rag_chain, execute_rag_pipeline
from langchain.memory import ConversationBufferMemory

# --- 1. Page Configuration ---
st.set_page_config(page_title="ADLM-2025 RAG Chatbot", page_icon="🔬", layout="centered")

# --- 2. Custom CSS for a Polished, Anchored UI ---
st.markdown("""
    <style>
        /* This provides padding at the bottom of the page to prevent the input from overlapping content */
        .main > div {
            padding-bottom: 8rem;
        }
        /* This robustly anchors the chat input and styles it correctly */
        div[data-testid="stChatInput"] {
            position: fixed;
            bottom: 1rem;
            width: 100%;
            max-width: 740px; /* Max width for centered layout */
            background-color: #0E1117;
            border: 1px solid rgba(255, 255, 255, 0.2);
            border-radius: 0.5rem;
            z-index: 100;
        }
        /* Removes the red border on focus for the text area */
        div[data-testid="stChatInput"] textarea:focus {
            border: none !important;
            box-shadow: none !important;
            outline: none !important;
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

# Display the entire chat history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message["role"] == "assistant" and message.get("sources"):
            display_sources_in_expander(message["sources"])

# Main interaction block
if prompt := st.chat_input("Ask a question about your documents..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        full_response, sources = "", []
        
        # The status box provides feedback but does NOT render the final content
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
                        if not result.get("is_grounded", True):
                            sources = []
                status_box.update(label="Answer generated!", state="complete", expanded=False)
            except Exception as e:
                app_logger.error(f"Error during RAG execution: {e}", exc_info=True)
                full_response = "An error occurred. Please check the logs and try again."
                status_box.update(label="Error", state="error", expanded=False)

        # Render the final content OUTSIDE the status box to ensure it persists
        response_placeholder.markdown(full_response)
        if sources:
            display_sources_in_expander(sources)

    # Add the final, complete message to the session state
    st.session_state.messages.append({
        "role": "assistant",
        "content": full_response,
        "sources": sources
    })

# --- 6. System Loading Failure ---
if not all([vector_store, llm]):
    st.error("🔴 **System Failure:** Please check logs and ensure Ollama is running.")