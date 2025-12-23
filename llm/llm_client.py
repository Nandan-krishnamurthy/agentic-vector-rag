"""
LLM Client for Groq API
Provides a simple interface to call Groq's language models for RAG answer generation
"""

import os
from dotenv import load_dotenv
from groq import Groq

# Load environment variables from .env file
load_dotenv()


def call_llm(prompt: str, temperature: float = 0.2) -> str:
    """
    Call Groq's LLM with the given prompt and return the generated text.
    
    Args:
        prompt: Text prompt to send to the LLM
        temperature: Controls randomness (0.0 = focused, 2.0 = creative). Default: 0.2
    
    Returns:
        Generated text response from the LLM
    """
    # Get API key from environment
    api_key = os.getenv("GROQ_API_KEY")
    
    if not api_key:
        raise ValueError("GROQ_API_KEY not found in environment variables")
    
    # Initialize Groq client
    client = Groq(api_key=api_key)
    
    # Call the LLM
    response = client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[
            {"role": "user", "content": prompt}
        ],
        temperature=temperature,
        max_tokens=1024
    )
    
    # Extract and return the text response
    return response.choices[0].message.content


def call_llm_with_context(question: str, context: str, temperature: float = 0.2) -> str:
    """
    Call Groq's LLM with a question and retrieved context for RAG.
    
    Args:
        question: User's question
        context: Retrieved document context
        temperature: Controls randomness. Default: 0.2
    
    Returns:
        Generated answer based on the context
    """
    prompt = f"""Answer the following question based on the provided context. If the context doesn't contain relevant information, say so.

Context:
{context}

Question: {question}

Answer:"""
    
    return call_llm(prompt, temperature)
