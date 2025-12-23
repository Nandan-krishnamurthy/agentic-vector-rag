"""
Agentic RAG Agent
Decides whether document retrieval from vector database is needed based on user query
"""

from typing import List


def should_retrieve_documents(query: str) -> bool:
    """
    Determine if document retrieval is needed for the given query.
    
    Agent Logic:
    - Greetings and casual conversation → No retrieval (answer directly)
    - Informational questions → Retrieval needed (search documents)
    
    This is a simple rule-based agent that uses keyword patterns to make decisions.
    
    Args:
        query: User's question or message
    
    Returns:
        True if document retrieval is needed, False otherwise
    """
    query_lower = query.lower().strip()
    
    # Check if query is too short (likely a greeting)
    if len(query_lower.split()) <= 2:
        # Single or two-word queries like "hi", "hello there"
        if any(greeting in query_lower for greeting in ["hi", "hello", "hey", "thanks", "bye"]):
            return False
    
    # Greetings and casual phrases - no retrieval needed
    greeting_patterns = [
        "hi", "hello", "hey", "good morning", "good afternoon", 
        "good evening", "how are you", "what's up", "thanks", 
        "thank you", "bye", "goodbye", "ok", "okay"
    ]
    
    for pattern in greeting_patterns:
        if query_lower == pattern or query_lower.startswith(pattern + " ") or query_lower.endswith(" " + pattern):
            return False
    
    # Informational question patterns - retrieval needed
    informational_keywords = [
        "what", "how", "why", "when", "where", "who",
        "explain", "describe", "tell me", "show me",
        "can you", "could you", "define", "meaning",
        "difference between", "compare", "list", "summarize"
    ]
    
    for keyword in informational_keywords:
        if keyword in query_lower:
            return True
    
    # Questions ending with '?' likely need retrieval
    if query.strip().endswith("?"):
        return True
    
    # Default: retrieve if query is reasonably long
    # Short queries without informational keywords probably don't need retrieval
    word_count = len(query_lower.split())
    return word_count >= 3


def classify_query_intent(query: str) -> str:
    """
    Classify the intent of the user's query.
    
    Args:
        query: User's question or message
    
    Returns:
        Intent classification: 'greeting', 'informational', 'conversational', or 'unknown'
    """
    query_lower = query.lower().strip()
    
    # Check for greetings
    greeting_patterns = ["hi", "hello", "hey", "good morning", "good afternoon", "good evening"]
    if any(pattern in query_lower for pattern in greeting_patterns):
        return "greeting"
    
    # Check for informational queries
    informational_keywords = [
        "what", "how", "why", "when", "where", "who",
        "explain", "describe", "tell me", "define"
    ]
    if any(keyword in query_lower for keyword in informational_keywords):
        return "informational"
    
    # Check for conversational queries
    conversational_patterns = ["thanks", "thank you", "ok", "okay", "bye", "goodbye"]
    if any(pattern in query_lower for pattern in conversational_patterns):
        return "conversational"
    
    return "unknown"


def get_agent_decision(query: str) -> dict:
    """
    Get a detailed decision from the agent about how to handle the query.
    
    Args:
        query: User's question or message
    
    Returns:
        Dict with 'retrieve' (bool), 'intent' (str), and 'reasoning' (str)
    """
    intent = classify_query_intent(query)
    retrieve = should_retrieve_documents(query)
    
    if intent == "greeting":
        reasoning = "Query is a greeting - no document retrieval needed"
    elif intent == "conversational":
        reasoning = "Query is conversational - no document retrieval needed"
    elif intent == "informational":
        reasoning = "Query is informational - document retrieval recommended"
    else:
        if retrieve:
            reasoning = "Query appears to need information - document retrieval recommended"
        else:
            reasoning = "Query is unclear - no document retrieval needed"
    
    return {
        "retrieve": retrieve,
        "intent": intent,
        "reasoning": reasoning
    }
