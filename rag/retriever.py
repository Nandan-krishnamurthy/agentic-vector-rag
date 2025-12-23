"""
Retriever for RAG System
Retrieves relevant document chunks from the vector store based on user queries
"""

from typing import List, Dict, Any


def retrieve_documents(
    query: str,
    vector_store,
    top_k: int = 3
) -> List[Dict[str, Any]]:
    """
    Retrieve the most relevant documents for a given query.
    
    Args:
        query: User's question or search query
        vector_store: FAISS vector store instance with similarity_search method
        top_k: Number of top results to return (default: 3)
    
    Returns:
        List of dicts containing relevant document chunks with content and metadata
    """
    results = vector_store.similarity_search(query, k=top_k)
    return results


def retrieve_context(
    query: str,
    vector_store,
    top_k: int = 3
) -> str:
    """
    Retrieve relevant documents and combine them into a single context string.
    
    Args:
        query: User's question or search query
        vector_store: FAISS vector store instance with similarity_search method
        top_k: Number of top results to return (default: 3)
    
    Returns:
        Combined text from all retrieved documents
    """
    results = retrieve_documents(query, vector_store, top_k)
    
    context_parts = []
    for i, result in enumerate(results, 1):
        content = result.get('content', '')
        context_parts.append(f"[Document {i}]\n{content}")
    
    return "\n\n".join(context_parts)


def retrieve_with_sources(
    query: str,
    vector_store,
    top_k: int = 3
) -> Dict[str, Any]:
    """
    Retrieve relevant documents with source information.
    
    Args:
        query: User's question or search query
        vector_store: FAISS vector store instance with similarity_search method
        top_k: Number of top results to return (default: 3)
    
    Returns:
        Dict with 'context' (combined text) and 'sources' (list of metadata)
    """
    results = retrieve_documents(query, vector_store, top_k)
    
    context_parts = []
    sources = []
    
    for i, result in enumerate(results, 1):
        content = result.get('content', '')
        metadata = result.get('metadata', {})
        
        context_parts.append(f"[Document {i}]\n{content}")
        sources.append({
            'rank': i,
            'source': metadata.get('source', 'unknown'),
            'page': metadata.get('page', 'N/A'),
            'score': result.get('score', 0.0)
        })
    
    return {
        'context': "\n\n".join(context_parts),
        'sources': sources
    }
