# --- Filename: src/core/rag_pipeline.py ---

import os
from typing import List, Tuple, Dict, Any, Generator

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
    """
    Initializes and returns the LLM for RAG, connected to a local Ollama instance.
    """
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
    """
    Creates the RAG conversational retrieval chain.
    """
    retriever = vector_store.as_retriever(search_kwargs={"k": 10})
    
    combine_docs_chain_kwargs = {"prompt": RAG_PROMPT_TEMPLATE}

    chain = ConversationalRetrievalChain.from_llm(
        llm=llm,
        retriever=retriever,
        memory=memory,
        return_source_documents=True,
        combine_docs_chain_kwargs=combine_docs_chain_kwargs,
        return_generated_question=True,
    )
    return chain

def _rerank_documents(query: str, documents: List[Document]) -> List[Document]:
    """
    Re-ranks a list of documents against a query using a cross-encoder model.
    """
    if not documents:
        return []
        
    app_logger.info(f"Re-ranking {len(documents)} documents for query: '{query[:50]}...'")
    model = CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')
    
    pairs = [[query, doc.page_content] for doc in documents]
    scores = model.predict(pairs)
    
    doc_scores = list(zip(documents, scores))
    doc_scores.sort(key=lambda x: x[1], reverse=True)
    
    reranked_docs = [doc for doc, score in doc_scores[:5]]
    app_logger.info("Re-ranking complete.")
    return reranked_docs


def execute_rag_pipeline(chain: ConversationalRetrievalChain, query: str, chat_history: List[Tuple[str, str]]) -> Generator[Dict[str, Any], None, None]:
    """
    Executes the full RAG pipeline as a generator to support streaming.

    This function yields dictionaries at various stages:
    1.  Yields retrieved source documents.
    2.  Yields each token of the generated answer.
    3.  Yields the final validation result (is_grounded flag).

    Args:
        chain (ConversationalRetrievalChain): The RAG chain object.
        query (str): The user's question.
        chat_history (List[Tuple[str, str]]): The history of the conversation.
    """
    try:
        # --- Part 1: Data Retrieval and Preparation (Non-Streaming) ---
        app_logger.info("Pipeline Step 1: Retrieving and re-ranking documents...")
        retriever = chain.retriever
        initial_docs = retriever.invoke(query)
        reranked_docs = _rerank_documents(query, initial_docs)

        if not reranked_docs:
            yield {"answer": "I'm sorry, but I couldn't find any relevant information in the documents to answer your question.", "source_documents": []}
            return

        question_generator_chain = chain.question_generator
        new_question_result = question_generator_chain.invoke({"question": query, "chat_history": chat_history})
        new_question = new_question_result.get('text', query)

        yield {"source_documents": reranked_docs}

        # --- Part 2: Answer Generation (Streaming) ---
        app_logger.info("Pipeline Step 2: Streaming generated answer...")
        combine_docs_chain = chain.combine_docs_chain
        
        context = "\n\n".join([doc.page_content for doc in reranked_docs])
        
        # Manually invoke the components to enable streaming from the LLM
        prompt = RAG_PROMPT_TEMPLATE.format(context=context, question=new_question)
        llm = get_rag_llm() # Get a fresh LLM instance for streaming
        
        full_answer = ""
        for token in llm.stream(prompt):
            full_answer += token
            yield {"answer_token": token}
        
        # --- Part 3: Validation (Non-Streaming) ---
        app_logger.info("Pipeline Step 3: Validating answer...")
        validation_llm = Ollama(model=LOCAL_CHAT_MODEL, temperature=0.0)
        validation_prompt_str = """Given the question and answer, and the context they were based on, determine if the answer is factually supported by the context.
        Respond with only the single word 'GROUNDED' or 'NOT_GROUNDED'.
        Context: {context}\n---\nQuestion: {question}\n---\nAnswer: {answer}\nClassification:"""
        validation_prompt = PromptTemplate.from_template(validation_prompt_str)
        validation_chain = validation_prompt | validation_llm
        
        classification = validation_chain.invoke({"context": context, "question": query, "answer": full_answer})
        is_grounded = "NOT_GROUNDED" not in classification.upper()
        
        yield {"final_answer": full_answer, "is_grounded": is_grounded}

    except Exception as e:
        app_logger.error(f"Error in RAG pipeline generator: {e}", exc_info=True)
        yield {"answer": "Sorry, an error occurred while processing your request.", "source_documents": []}