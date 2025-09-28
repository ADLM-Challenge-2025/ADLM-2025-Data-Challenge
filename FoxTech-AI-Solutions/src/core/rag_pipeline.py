import os
from typing import List, Tuple, Dict, Any

from langchain.chains import ConversationalRetrievalChain
from langchain.memory import ConversationBufferMemory
from langchain.prompts import PromptTemplate
from langchain_community.llms import Ollama
from langchain_core.documents import Document
from langchain_chroma import Chroma

from src.config import LOCAL_CHAT_MODEL
from src.utils.logger_setup import app_logger

def get_rag_llm(model_name: str = LOCAL_CHAT_MODEL, temperature: float = 0.3) -> Ollama:
    """Initializes and returns the LLM for RAG, connected to a local Ollama instance."""
    return Ollama(model=model_name, temperature=temperature)

RAG_PROMPT_TEMPLATE_STR = """You are an AI assistant for the ADLM-2025 Data Challenge. Your task is to answer the user's question based ONLY on the provided context.
Provide a clear and concise answer. If the context contains relevant details, summarize them.
If the information is not in the context, state that you cannot answer based on the provided documents. Do not make up information.

Context:
{context}

---
Question: {question}
Answer:"""
RAG_PROMPT_TEMPLATE = PromptTemplate.from_template(RAG_PROMPT_TEMPLATE_STR)

def create_rag_chain(llm: Ollama, vector_store: Chroma, memory: ConversationBufferMemory) -> ConversationalRetrievalChain:
    """Creates the RAG conversational retrieval chain."""
    retriever = vector_store.as_retriever(search_kwargs={"k": 5})
    
    combine_docs_chain_kwargs = {"prompt": RAG_PROMPT_TEMPLATE}

    chain = ConversationalRetrievalChain.from_llm(
        llm=llm,
        retriever=retriever,
        memory=memory,
        return_source_documents=True,
        combine_docs_chain_kwargs=combine_docs_chain_kwargs,
    )
    return chain

def validate_answer_and_sources(chain: ConversationalRetrievalChain, query: str, chat_history: List[Tuple[str, str]]) -> Dict[str, Any]:
    """
    Executes the RAG query and then performs a validation step to decide if sources should be shown.
    """
    app_logger.info(f"Executing RAG query: {query[:50]}...")
    try:
        response = chain.invoke({"question": query, "chat_history": chat_history})
        app_logger.info("RAG query successful. Now validating answer...")
        
        # --- The Validation Logic ---
        validation_llm = Ollama(model=LOCAL_CHAT_MODEL, temperature=0.0)
        validation_prompt_str = """Given the user's question and the generated answer, determine if the answer is a refusal to answer.
        A refusal is any statement that says the information is not available, cannot be found, or is not in the context.
        Respond with only the single word 'REFUSAL' or 'ANSWERED'.

        Question: {question}
        Answer: {answer}
        
        Classification:"""
        
        validation_prompt = PromptTemplate.from_template(validation_prompt_str)
        validation_chain = validation_prompt | validation_llm
        
        classification = validation_chain.invoke({"question": query, "answer": response["answer"]})
        
        app_logger.info(f"Validation classification: '{classification.strip()}'")

        # If the LLM classifies the answer as a refusal, clear the source documents.
        if "REFUSAL" in classification.upper():
            app_logger.info("Answer is a refusal. Clearing source documents.")
            response["source_documents"] = []

        return response

    except Exception as e:
        app_logger.error(f"Error in RAG query execution or validation: {e}", exc_info=True)
        return {"answer": "Sorry, an error occurred while processing your request.", "source_documents": []}


def format_sources(source_documents: List[Document]) -> str:
    """Formats source documents for display. Will not produce output if the list is empty."""
    if not source_documents:
        return ""
    
    unique_sources = {os.path.basename(doc.metadata.get("source", "Unknown")) for doc in source_documents}
            
    if not unique_sources:
        return ""

    sources_list_str = "\n".join([f"- {src}" for src in sorted(list(unique_sources))])
    return f"\n\n**Sources:**\n{sources_list_str}"