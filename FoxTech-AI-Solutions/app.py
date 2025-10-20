# ADLM-2025 RAG Chatbot Application
# 
# This Streamlit application provides a conversational interface for querying documents
# using a Retrieval-Augmented Generation (RAG) pipeline with local LLM integration.

import streamlit as st
from src.utils.logger_setup import app_logger
from src.utils.chroma_helpers import load_vector_store
from src.utils.ui_helpers import display_sources_in_expander
from src.core.rag_pipeline import get_rag_llm, create_rag_chain, execute_rag_pipeline
from src.utils.feedback_logger import log_interaction
from langchain.memory import ConversationBufferMemory

# --- 1. Page Configuration ---
st.set_page_config(page_title="ADLM-2025 RAG Chatbot", page_icon="🔬", layout="centered")

# --- 2. Custom CSS ---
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
    # Initialize core system components for the RAG pipeline
    app_logger.info("Loading system resources...")
    vector_store = load_vector_store()
    if vector_store is None: return None, None
    llm = get_rag_llm()
    app_logger.info("System resources loaded successfully.")
    return vector_store, llm

vector_store, llm = load_system()

# --- 4. Session State & Feedback Handling ---
def initialize_session_state():
    # Initialize session state variables for conversation memory and UI state
    if "memory" not in st.session_state:
        st.session_state.memory = ConversationBufferMemory(memory_key="chat_history", return_messages=True, output_key='answer')
    if "rag_chain" not in st.session_state and vector_store and llm:
        st.session_state.rag_chain = create_rag_chain(llm, vector_store, st.session_state.memory)
    if "messages" not in st.session_state:
        st.session_state.messages = []

def handle_feedback(message_index: int, feedback_type: str):
    """
    This callback function is triggered when a feedback button is clicked.
    It logs the interaction and updates the session state to disable the buttons.
    """
    # Extract the user question and assistant response from message history
    if message_index > 0:
        user_question = st.session_state.messages[message_index - 1]["content"]
        assistant_response = st.session_state.messages[message_index]
        
        log_interaction(
            question=user_question,
            answer=assistant_response["content"],
            sources=assistant_response.get("sources", []),
            feedback=feedback_type,
            is_grounded=assistant_response.get("is_grounded")
        )
        # Update message state to prevent duplicate feedback submissions
        st.session_state.messages[message_index]["feedback_given"] = True
        app_logger.info(f"Feedback '{feedback_type}' logged for message index {message_index}.")

initialize_session_state()

# --- 5. Main UI Logic ---
st.title("🔬 ADLM-2025 RAG Chatbot")

# Display conversation history with feedback options
for i, message in enumerate(st.session_state.messages):
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message["role"] == "assistant" and message.get("sources"):
            display_sources_in_expander(message["sources"])
        
        # Display feedback buttons for assistant responses that haven't been rated
        if message["role"] == "assistant" and message["content"]:
            feedback_given = message.get("feedback_given", False)
            feedback_cols = st.columns([1, 1, 10])
            with feedback_cols[0]:
                st.button("👍", key=f"up_{i}", on_click=handle_feedback, args=(i, "like"), disabled=feedback_given)
            with feedback_cols[1]:
                st.button("👎", key=f"down_{i}", on_click=handle_feedback, args=(i, "dislike"), disabled=feedback_given)

# Handle user input and trigger response generation
if prompt := st.chat_input("Ask a question about your documents..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    st.rerun()

# Generate assistant response when a new user message is detected
if st.session_state.messages and st.session_state.messages[-1]["role"] == "user":
    user_prompt = st.session_state.messages[-1]["content"]
    
    # Create placeholder for assistant response to enable streaming display
    st.session_state.messages.append({"role": "assistant", "content": "", "sources": [], "is_grounded": None})
    
    with st.chat_message("assistant"):
        with st.status("Thinking...", expanded=True) as status_box:
            full_response, sources, is_grounded = "", [], False
            response_placeholder = st.empty()
            try:
                generator = execute_rag_pipeline(st.session_state.rag_chain, user_prompt)
                for result in generator:
                    if "status" in result: 
                        status_box.update(label=result["status"])
                    elif "source_documents" in result: 
                        sources = result["source_documents"]
                    elif "answer_token" in result: 
                        full_response += result["answer_token"]
                        # Display streaming response with cursor indicator
                        response_placeholder.markdown(full_response + "▌")
                    elif "final_answer" in result:
                        full_response = result["final_answer"]
                        is_grounded = result.get("is_grounded", True)
                status_box.update(label="Answer generated!", state="complete", expanded=False)
            except Exception as e:
                app_logger.error(f"Error during RAG execution: {e}", exc_info=True)
                full_response = "An error occurred."
                status_box.update(label="Error", state="error")
        
        response_placeholder.markdown(full_response)
    
    # Store final response data and refresh UI to show feedback buttons
    st.session_state.messages[-1].update({
        "content": full_response,
        "sources": sources if is_grounded else [],
        "is_grounded": is_grounded
    })
    
    # Refresh the interface to display feedback options for the new response
    st.rerun()

# --- 6. System Loading Failure ---
if not all([vector_store, llm]):
    st.error("🔴 **System Failure:** Please check logs and ensure Ollama is running.")