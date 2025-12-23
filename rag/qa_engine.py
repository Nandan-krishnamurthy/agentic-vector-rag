"""
QA Engine for Agentic RAG System
Combines agent decision-making, document retrieval, and LLM generation
"""

from agent.agent import should_retrieve_documents
from rag.retriever import retrieve_context
from llm.llm_client import call_llm


def generate_answer(question: str, vector_store, top_k: int = 3) -> str:
    """
    Generate an answer to the user's question using agentic RAG.
    
    Workflow:
    1. Agent decides if document retrieval is needed
    2. If yes: retrieve relevant documents and generate context-aware answer
    3. If no: generate answer directly without retrieval
    
    Args:
        question: User's question or message
        vector_store: FAISS vector store instance for document retrieval
        top_k: Number of top documents to retrieve (default: 3)
    
    Returns:
        Generated answer text
    """
    # Step 1: Agent decides if retrieval is needed
    needs_retrieval = should_retrieve_documents(question)
    
    if needs_retrieval:
        # Step 2: Retrieve relevant documents
        context = retrieve_context(question, vector_store, top_k)
        
        # Step 3: Create prompt with context and question
        prompt = f"""Answer the following question based on the provided context. Be concise and accurate.

Context:
{context}

Question: {question}

Answer:"""
        
        # Step 4: Generate answer using LLM with context
        answer = call_llm(prompt)
    
    else:
        # No retrieval needed - answer directly
        answer = call_llm(question)
    
    return answer


def generate_answer_with_sources(question: str, vector_store, top_k: int = 3) -> dict:
    """
    Generate an answer with source citations.
    
    Args:
        question: User's question or message
        vector_store: FAISS vector store instance for document retrieval
        top_k: Number of top documents to retrieve (default: 3)
    
    Returns:
        Dict with 'answer' (str), 'used_retrieval' (bool), and 'sources' (list)
    """
    from rag.retriever import retrieve_with_sources
    
    # Agent decides if retrieval is needed
    needs_retrieval = should_retrieve_documents(question)
    
    if needs_retrieval:
        # Retrieve documents with source information
        retrieval_result = retrieve_with_sources(question, vector_store, top_k)
        context = retrieval_result['context']
        sources = retrieval_result['sources']
        
        # Create prompt with context
        prompt = f"""Answer the following question based on the provided context. Be concise and accurate.

Context:
{context}

Question: {question}

Answer:"""
        
        answer = call_llm(prompt)
        
        return {
            'answer': answer,
            'used_retrieval': True,
            'sources': sources
        }
    
    else:
        # Answer directly without retrieval
        answer = call_llm(question)
        
        return {
            'answer': answer,
            'used_retrieval': False,
            'sources': []
        }
