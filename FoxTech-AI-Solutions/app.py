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

# Main interaction block
if prompt := st.chat_input("Ask a question about your documents..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        # 1. Create placeholders for the FINAL content FIRST, outside the status box.
        response_placeholder = st.empty()
        sources_placeholder = st.empty()
        
        full_response, sources, is_grounded = "", [], False

        # 2. Use st.status ONLY for displaying the temporary status label.
        with st.status("Thinking...", expanded=True) as status_box:
            try:
                generator = execute_rag_pipeline(st.session_state.rag_chain, prompt)
                for result in generator:
                    if "status" in result:
                        status_box.update(label=result["status"])
                    elif "source_documents" in result:
                        sources = result["source_documents"]
                    elif "answer_token" in result:
                        full_response += result["answer_token"]
                        # Write the streaming text to the permanent placeholder.
                        response_placeholder.markdown(full_response + "▌")
                    elif "final_answer" in result:
                        full_response = result["final_answer"]
                        is_grounded = result.get("is_grounded", False)

                # 3. Once done, the status box will collapse, but it contains NO content.
                status_box.update(label="Answer generated!", state="complete", expanded=False)

            except Exception as e:
                app_logger.error(f"Error during RAG execution: {e}", exc_info=True)
                full_response = "An error occurred. Please check the logs."
                status_box.update(label="Error", state="error")
        
        # 4. Render the final, complete content into the permanent placeholders.
        response_placeholder.markdown(full_response)
        if sources and is_grounded:
            with sources_placeholder.container():
                 display_sources_in_expander(sources)

    # Add the final message to the session state for history.
    st.session_state.messages.append({
        "role": "assistant",
        "content": full_response,
        "sources": sources if is_grounded else []
    })