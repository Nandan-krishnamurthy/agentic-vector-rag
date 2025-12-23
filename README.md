# Agentic Document Assistant using Vector Search

A Retrieval-Augmented Generation (RAG) system that intelligently decides when to retrieve information from documents versus answering directly. Built with Python, Streamlit, FAISS, and Groq.

## Table of Contents

- [Project Overview](#project-overview)
- [Problem Statement](#problem-statement)
- [Architecture](#architecture)
- [How the Agent Works](#how-the-agent-works)
- [Tech Stack](#tech-stack)
- [Folder Structure](#folder-structure)
- [Installation and Setup](#installation-and-setup)
- [Environment Variables](#environment-variables)
- [How to Run](#how-to-run)
- [Performance and Scalability](#performance-and-scalability)
- [Future Improvements](#future-improvements)

## Project Overview

This project implements an **Agentic RAG** (Retrieval-Augmented Generation) system that allows users to upload PDF documents and ask questions about them. Unlike traditional RAG systems that always perform retrieval, this system uses an intelligent agent to decide whether document retrieval is necessary based on the user's query.

**Key Features:**
- Upload and process PDF documents (tested with 250+ page documents)
- Automatic text chunking and vector embedding
- Intelligent agent-based decision making
- Fast semantic search using FAISS
- Natural language responses powered by Groq's LLM
- Simple and intuitive Streamlit interface

## Problem Statement

Traditional RAG systems perform document retrieval for every user query, even when it's unnecessary (e.g., greetings, simple conversations). This leads to:
- Wasted computational resources
- Slower response times
- Higher API costs
- Poor user experience for non-informational queries

**Solution:** An agentic RAG system that intelligently determines when retrieval is needed, improving efficiency and user experience.

## Architecture

The system follows a modular architecture with four main components:

### 1. Document Processing Pipeline
- **PDF Loader**: Extracts text from uploaded PDF documents
- **Text Splitter**: Chunks documents into smaller segments (1000 characters with 200-character overlap)
- **Embedding Model**: Converts text chunks into vector representations using Sentence Transformers

### 2. Vector Store
- **FAISS Index**: Stores document embeddings for efficient similarity search
- **Metadata Storage**: Maintains document metadata (source, page numbers)
- **Retrieval**: Returns top-k most relevant chunks for a given query

### 3. Agent Decision Layer
- **Rule-Based Agent**: Analyzes user queries to determine if retrieval is needed
- **Intent Classification**: Distinguishes between greetings, informational queries, and conversational inputs
- **Decision Logic**: Routes queries to either direct LLM response or RAG pipeline

### 4. Question-Answering Engine
- **Context Integration**: Combines retrieved documents with user queries
- **LLM Generation**: Uses Groq's LLM to generate natural language responses
- **Source Attribution**: Tracks which documents were used to answer queries

### High-Level Flow

```
User Query → Agent Decision → [Retrieval Needed?]
                               ↓              ↓
                            Yes              No
                               ↓              ↓
                    Retrieve Documents    Direct LLM
                               ↓              ↓
                    Generate Answer ← ← ← ← ←
                               ↓
                        Return Response
```

## How the Agent Works

The agent uses a **rule-based approach** to classify user queries:

### Decision Logic

**No Retrieval Needed:**
- Greetings: "hi", "hello", "hey"
- Conversational phrases: "thanks", "goodbye", "ok"
- Short non-informational queries

**Retrieval Required:**
- Questions starting with: "what", "how", "why", "when", "where", "who"
- Queries with keywords: "explain", "describe", "tell me", "define"
- Any query ending with "?"
- Long-form informational requests

### Example Classifications

| Query | Retrieval | Reasoning |
|-------|-----------|-----------|
| "Hello" | No | Greeting |
| "What is machine learning?" | Yes | Informational question |
| "Explain the methodology" | Yes | Explanation request |
| "Thanks!" | No | Conversational |
| "How does this work?" | Yes | Question with informational intent |

## Tech Stack

### Backend
- **Python 3.8+**: Core programming language
- **LangChain**: Document loading and text processing
- **Sentence Transformers**: Text embedding (all-MiniLM-L6-v2)
- **FAISS**: Vector similarity search
- **PyPDF**: PDF document parsing
- **python-dotenv**: Environment variable management

### Frontend
- **Streamlit**: Web application framework

### Cloud Services
- **Groq**: Cloud-based LLM API (llama-3.1-8b-instant model)

## Folder Structure

```
agentic-vector-rag/
│
├── agent/
│   └── agent.py                 # Agent decision logic
│
├── llm/
│   └── llm_client.py            # Groq API client
│
├── rag/
│   ├── loader.py                # PDF loading and chunking
│   ├── vector_store.py          # FAISS vector store implementation
│   ├── retriever.py             # Document retrieval functions
│   └── qa_engine.py             # Question-answering engine
│
├── app.py                       # Streamlit application
├── requirements.txt             # Python dependencies
└── README.md                    # Project documentation
```

## Installation and Setup

### Prerequisites

- Python 3.8 or higher
- pip package manager
- Groq API key (free tier available at [groq.com](https://groq.com))

### Step-by-Step Installation

1. **Clone the repository**
   ```bash
   git clone <repository-url>
   cd agentic-vector-rag
   ```

2. **Create a virtual environment** (recommended)
   ```bash
   python -m venv env
   ```

3. **Activate the virtual environment**
   - Windows:
     ```bash
     .\env\Scripts\activate
     ```
   - macOS/Linux:
     ```bash
     source env/bin/activate
     ```

4. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

5. **Create a `.env` file** in the project root
   ```bash
   # Create .env file
   echo GROQ_API_KEY=your_api_key_here > .env
   ```

## Environment Variables

Create a `.env` file in the project root directory with the following variable:

```env
GROQ_API_KEY=your_groq_api_key_here
```

**How to get a Groq API key:**
1. Visit [console.groq.com](https://console.groq.com)
2. Sign up for a free account
3. Navigate to API Keys section
4. Generate a new API key
5. Copy and paste it into your `.env` file

**Security Note:** Never commit your `.env` file to version control. The `.gitignore` file should include `.env`.

## How to Run

1. **Ensure your virtual environment is activated**
   ```bash
   # Windows
   .\env\Scripts\activate
   
   # macOS/Linux
   source env/bin/activate
   ```

2. **Verify your `.env` file contains your Groq API key**
   ```bash
   # Check if .env exists
   cat .env  # macOS/Linux
   type .env # Windows
   ```

3. **Run the Streamlit application**
   ```bash
   streamlit run app.py
   ```

4. **Access the application**
   - The app will automatically open in your default browser
   - If not, navigate to: `http://localhost:8501`

5. **Use the application**
   - Click "Browse files" in the sidebar to upload a PDF
   - Wait for the document to be processed and indexed
   - Type your question in the text input field
   - Click "Get Answer" to receive a response

## Performance and Scalability

### Current Performance

**Document Processing:**
- 250-page PDF: ~30-60 seconds for loading and embedding
- Chunk creation: ~500-1000 chunks for a typical 250-page document
- Embedding model: 384-dimensional vectors using all-MiniLM-L6-v2

**Query Performance:**
- Agent decision: < 10ms (rule-based, no API calls)
- FAISS similarity search: < 100ms for 1000+ chunks
- LLM response: 1-3 seconds (depends on Groq API latency)
- End-to-end query time: ~2-4 seconds

### Scalability Considerations

**Current Limitations:**
- In-memory vector store (data lost on restart)
- Single document support per session
- No concurrent user handling

**Recommended Improvements for Production:**

1. **Persistent Vector Storage**
   - Save FAISS index to disk
   - Load pre-existing indexes on startup
   - Implement index versioning

2. **Database Integration**
   - PostgreSQL with pgvector for persistent storage
   - MongoDB for document metadata
   - Redis for caching frequently accessed chunks

3. **Batch Processing**
   - Process multiple documents simultaneously
   - Queue-based document processing (Celery, RQ)
   - Background workers for embedding generation

4. **Advanced Agent**
   - Replace rule-based agent with LLM-based classification
   - Multi-step reasoning for complex queries
   - Tool-calling for specialized tasks

5. **API Layer**
   - FastAPI backend for RESTful API
   - Separate frontend and backend
   - Authentication and rate limiting

6. **Monitoring**
   - Logging for all queries and responses
   - Performance metrics (latency, retrieval accuracy)
   - Error tracking and alerting

### Scaling Strategy

**Small Scale (< 10 concurrent users):**
- Current architecture is sufficient
- Add disk-based FAISS persistence

**Medium Scale (10-100 concurrent users):**
- Deploy on cloud infrastructure (AWS, GCP, Azure)
- Use managed vector database (Pinecone, Weaviate)
- Implement caching layer
- Add load balancing

**Large Scale (100+ concurrent users):**
- Microservices architecture
- Distributed vector search
- Multi-region deployment
- CDN for static assets
- Horizontal scaling with Kubernetes

## Future Improvements

- Multi-document support (query across multiple PDFs)
- Conversation history and memory
- Advanced retrieval strategies (hybrid search, re-ranking)
- Support for other document formats (Word, Excel, PowerPoint)
- Chat interface with streaming responses
- Fine-tuned embedding models for domain-specific documents
- Integration with other LLM providers (OpenAI, Anthropic)
- User authentication and document management
- Analytics dashboard for query insights

---

**License:** MIT

