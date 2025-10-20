# RAG Pipeline Core Module
# 
# This module implements the Retrieval-Augmented Generation pipeline for document-based
# question answering, including document retrieval, re-ranking, and response generation.

import os
from typing import List, Dict, Any, Generator

from langchain.chains import ConversationalRetrievalChain
from langchain.memory import ConversationBufferMemory
from langchain.prompts import PromptTemplate
from langchain_community.llms import Ollama
from langchain_core.documents import Document
from langchain_chroma import Chroma
from sentence_transformers import CrossEncoder

from src.config import LOCAL_CHAT_MODEL
from src.utils.logger_setup import app_logger

def get_rag_llm(model_name: str = LOCAL_CHAT_MODEL, temperature: float = 0.3) -> Ollama:
    """Initializes and returns the LLM for RAG, connected to a local Ollama instance."""
    return Ollama(model=model_name, temperature=temperature)

RAG_PROMPT_TEMPLATE_STR = """You are an AI assistant for the ADLM-2025 Data Challenge. Your task is to answer the user's question based ONLY on the provided context and the recent conversation history.
Provide a clear, detailed, and concise answer. If the user is asking to expand on a previous point, use both the new context and the previous conversation to provide a comprehensive explanation.
If the information is not in the context, state that you cannot answer based on the provided documents. Do not make up information.

Previous Conversation:
{chat_history}

Context from Documents:
{context}

---
Question: {question}
Answer:"""
RAG_PROMPT_TEMPLATE = PromptTemplate.from_template(RAG_PROMPT_TEMPLATE_STR)

def create_rag_chain(llm: Ollama, vector_store: Chroma, memory: ConversationBufferMemory) -> ConversationalRetrievalChain:
    """Creates the RAG conversational retrieval chain."""
    retriever = vector_store.as_retriever(search_kwargs={"k": 10})
    
    combine_docs_chain_kwargs = {"prompt": RAG_PROMPT_TEMPLATE}

    chain = ConversationalRetrievalChain.from_llm(
        llm=llm,
        retriever=retriever,
        memory=memory,  # Enable conversation context awareness
        return_source_documents=True,
        combine_docs_chain_kwargs=combine_docs_chain_kwargs,
        return_generated_question=True,
    )
    return chain

def _rerank_documents(query: str, documents: List[Document]) -> List[Document]:
    """Re-ranks a list of documents against a query using a cross-encoder model."""
    if not documents: return []
    app_logger.info(f"Re-ranking {len(documents)} documents for query: '{query[:50]}...'")
    model = CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')
    pairs = [[query, doc.page_content] for doc in documents]
    scores = model.predict(pairs)
    doc_scores = list(zip(documents, scores))
    doc_scores.sort(key=lambda x: x[1], reverse=True)
    reranked_docs = [doc for doc, score in doc_scores[:5]]
    app_logger.info("Re-ranking complete.")
    return reranked_docs


def execute_rag_pipeline(chain: ConversationalRetrievalChain, query: str) -> Generator[Dict[str, Any], None, None]:
    """
    Executes the full RAG pipeline, yielding status updates and results.
    """
    try:
        yield {"status": "Analyzing conversation history..."}
        question_generator_chain = chain.question_generator
        if chain.memory.chat_memory.messages:
             new_question_result = question_generator_chain.invoke({"question": query, "chat_history": chain.memory.chat_memory.messages})
             standalone_question = new_question_result.get('text', query)
        else:
             standalone_question = query

        yield {"status": "Retrieving and re-ranking relevant documents..."}
        initial_docs = chain.retriever.invoke(standalone_question)
        reranked_docs = _rerank_documents(standalone_question, initial_docs)

        if not reranked_docs:
            yield {"answer": "I could not find relevant information in the documents to answer your question.", "source_documents": []}
            return
        
        yield {"source_documents": reranked_docs}
        
        yield {"status": "Generating the answer..."}
        context = "\n\n".join([doc.page_content for doc in reranked_docs])
        chat_history_str = "\n".join([f"{msg.type}: {msg.content}" for msg in chain.memory.chat_memory.messages])
        prompt = RAG_PROMPT_TEMPLATE.format(chat_history=chat_history_str, context=context, question=standalone_question)
        llm = get_rag_llm()
        
        full_answer = ""
        for token in llm.stream(prompt):
            full_answer += token
            yield {"answer_token": token}

        yield {"status": "Validating the answer ..."}
        validation_llm = Ollama(model=LOCAL_CHAT_MODEL, temperature=0.0)
        validation_prompt_str = """Given the question and the generated answer, determine if the answer is directly supported by the context.
        If the answer is not supported or if the question cannot be answered based on the provided documents, classify it as not grounded.
        Respond with only the single word 'GROUNDED' or 'NOT_GROUNDED'.
        Question: {question}
        
        Answer: {answer}
        
        Classification:"""
        validation_prompt = PromptTemplate.from_template(validation_prompt_str)
        validation_chain = validation_prompt | validation_llm
        classification = validation_chain.invoke({"question": standalone_question, "answer": full_answer})
        is_grounded = "GROUNDED" in classification.upper()

        # Store conversation in memory for context continuity
        chain.memory.save_context({"question": query}, {"answer": full_answer})
        
        yield {"final_answer": full_answer, "is_grounded": is_grounded}

    except Exception as e:
        app_logger.error(f"Error in RAG pipeline generator: {e}", exc_info=True)
        yield {"answer": "Sorry, an error occurred while processing your request.", "source_documents": []}