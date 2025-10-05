# --- Filename: src/core/rag_pipeline.py ---

import os
from typing import List, Tuple, Dict, Any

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

    Args:
        model_name (str): The name of the Ollama model to use.
        temperature (float): The temperature for the LLM's generation.

    Returns:
        Ollama: An instance of the Ollama LLM.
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

    Note: The re-ranking logic is handled separately in the 'validate_answer_and_sources'
    function to provide more control over the retrieval and validation pipeline.

    Args:
        llm (Ollama): The language model instance.
        vector_store (Chroma): The vector store instance for document retrieval.
        memory (ConversationBufferMemory): The conversation memory buffer.

    Returns:
        ConversationalRetrievalChain: The fully configured RAG chain.
    """
    # The retriever will now fetch a larger number of initial documents for re-ranking.
    retriever = vector_store.as_retriever(search_kwargs={"k": 10})
    
    combine_docs_chain_kwargs = {"prompt": RAG_PROMPT_TEMPLATE}

    chain = ConversationalRetrievalChain.from_llm(
        llm=llm,
        retriever=retriever,
        memory=memory,
        return_source_documents=True,
        combine_docs_chain_kwargs=combine_docs_chain_kwargs,
        # We will manually combine docs after re-ranking, so we use a simple chain here.
        return_generated_question=True,
    )
    return chain

def _rerank_documents(query: str, documents: List[Document]) -> List[Document]:
    """
    Re-ranks a list of documents against a query using a cross-encoder model.

    Args:
        query (str): The user's query.
        documents (List[Document]): The list of documents retrieved from the vector store.

    Returns:
        List[Document]: A sorted list of the top 5 most relevant documents.
    """
    if not documents:
        return []
        
    app_logger.info(f"Re-ranking {len(documents)} documents for query: '{query[:50]}...'")
    model = CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')
    
    # Create pairs of [query, document_content] for scoring
    pairs = [[query, doc.page_content] for doc in documents]
    
    # Predict the scores
    scores = model.predict(pairs)
    
    # Combine documents with their scores and sort
    doc_scores = list(zip(documents, scores))
    doc_scores.sort(key=lambda x: x[1], reverse=True)
    
    # Return the top 5 re-ranked documents
    reranked_docs = [doc for doc, score in doc_scores[:5]]
    app_logger.info("Re-ranking complete.")
    return reranked_docs


def validate_answer_and_sources(chain: ConversationalRetrievalChain, query: str, chat_history: List[Tuple[str, str]]) -> Dict[str, Any]:
    """
    Executes a custom RAG pipeline: retrieve, re-rank, generate, and validate.

    This function orchestrates the entire process:
    1. Retrieves initial documents from the vector store.
    2. Re-ranks these documents for relevance using a cross-encoder.
    3. Generates an answer based on the top re-ranked documents.
    4. Performs a groundedness check to verify if the answer is supported by the context.

    Args:
        chain (ConversationalRetrievalChain): The RAG chain object.
        query (str): The user's question.
        chat_history (List[Tuple[str, str]]): The history of the conversation.

    Returns:
        Dict[str, Any]: The final response dictionary.
    """
    app_logger.info(f"Executing custom RAG pipeline for query: {query[:50]}...")
    try:
        # Step 1: Retrieve initial documents
        retriever = chain.retriever
        # Removed 'clean_source_strings=True' as it's deprecated and causes TypeErrors with Chroma
        initial_docs = retriever.invoke(query) # Using .invoke() as per deprecation warning
        
        # Step 2: Re-rank the documents
        reranked_docs = _rerank_documents(query, initial_docs)

        if not reranked_docs:
            app_logger.warning("No relevant documents found after re-ranking.")
            # Fallback to a standard "no answer" message if no documents are found
            return {"answer": "I'm sorry, but I couldn't find any relevant information in the documents to answer your question.", "source_documents": []}

        # Step 3: Generate the answer using the re-ranked docs
        # We manually run the question generation and document combination parts of the chain
        question_generator_chain = chain.question_generator
        combine_docs_chain = chain.combine_docs_chain
        
        # Generate a standalone question from the chat history
        # The invoke method on question_generator_chain returns a dictionary
        new_question_result = question_generator_chain.invoke({"question": query, "chat_history": chat_history})
        new_question = new_question_result.get('text', query) # Default to original query if 'text' key is missing

        # Generate the answer
        # The combine_docs_chain expects a list of Document objects for 'input_documents'
        response = combine_docs_chain.invoke({
            "question": new_question,
            "input_documents": reranked_docs,
            "chat_history": chat_history
        })
        # The response from combine_docs_chain is a dict with 'output_text'
        answer = response.get('output_text', "Failed to generate an answer.")
        final_response = {"answer": answer, "source_documents": reranked_docs}

        # Step 4: Perform Groundedness Check
        context = "\n\n".join([doc.page_content for doc in reranked_docs])
        validation_llm = Ollama(model=LOCAL_CHAT_MODEL, temperature=0.0)
        validation_prompt_str = """Given the user's question, the provided context, and the generated answer, determine if the answer is factually supported by the context.
        The answer must be directly verifiable from the context.
        Respond with only the single word 'GROUNDED' or 'NOT_GROUNDED'.

        Context:
        {context}
        ---
        Question: {question}
        ---
        Answer: {answer}
        
        Classification:"""
        
        validation_prompt = PromptTemplate.from_template(validation_prompt_str)
        validation_chain = validation_prompt | validation_llm
        
        classification = validation_chain.invoke({
            "context": context,
            "question": query, 
            "answer": final_response["answer"]
        })
        
        app_logger.info(f"Groundedness check classification: '{classification.strip()}'")

        if "NOT_GROUNDED" in classification.upper():
            app_logger.info("Answer is not grounded. Clearing source documents.")
            final_response["source_documents"] = []

        return final_response

    except Exception as e:
        app_logger.error(f"Error in custom RAG pipeline: {e}", exc_info=True)
        return {"answer": "Sorry, an error occurred while processing your request.", "source_documents": []}


def format_sources(source_documents: List[Document]) -> str:
    """
    Formats source documents for display with enhanced details.

    Args:
        source_documents (List[Document]): A list of source Document objects.

    Returns:
        str: A formatted string for display, or an empty string if no sources are provided.
    """
    if not source_documents:
        return ""
    
    # Use a dictionary to store unique sources, keyed by (source_name, page_number)
    # This handles cases where multiple chunks come from the same page/document
    unique_sources = {}
    for doc in source_documents:
        source_name = os.path.basename(doc.metadata.get("source", "Unknown"))
        page_number = doc.metadata.get("page", -1) # Use -1 for pages not found
        
        source_key = (source_name, page_number)

        # Only add if this source/page combination hasn't been processed yet,
        # or if we want to use the first occurrence's content snippet.
        if source_key not in unique_sources:
            unique_sources[source_key] = doc.page_content

    if not unique_sources:
        return ""

    # Sort sources by filename and then page number for consistent output
    sorted_sources = sorted(unique_sources.items(), key=lambda item: (item[0][0], item[0][1]))

    sources_list_str = []
    for (source_name, page_number), content in sorted_sources:
        # Create a clean snippet of the content for display
        content_snippet = content.strip().replace("\n", " ")
        content_snippet = " ".join(content_snippet.split())[:200] # Limit snippet length
        
        # Add 1 to page_number for human-readable format (pages are 0-indexed)
        display_page = page_number + 1 if isinstance(page_number, int) and page_number >= 0 else "N/A"

        detail_str = f"- **{source_name}** (Page: {display_page})"
        sources_list_str.append(detail_str)
            
    return f"\n\n**Sources:**\n" + "\n".join(sources_list_str)