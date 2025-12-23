"""
Agentic RAG Streamlit Application
Upload PDFs and ask questions using intelligent document retrieval
"""

import streamlit as st
import tempfile
import os
from pathlib import Path

from rag.loader import create_loader
from rag.vector_store import FAISSVectorStore
from rag.qa_engine import generate_answer


# Page configuration
st.set_page_config(
    page_title="Agentic RAG System",
    page_icon="🤖",
    layout="centered"
)

# Title
st.title("🤖 Agentic RAG System")
st.write("Upload a PDF document and ask questions about it")

# Initialize session state for vector store
if 'vector_store' not in st.session_state:
    st.session_state.vector_store = None
if 'document_loaded' not in st.session_state:
    st.session_state.document_loaded = False

# Sidebar for PDF upload
st.sidebar.header("📄 Document Upload")

uploaded_file = st.sidebar.file_uploader(
    "Upload a PDF file",
    type=['pdf'],
    help="Upload a PDF document to build the knowledge base"
)

# Process uploaded PDF
if uploaded_file is not None:
    if not st.session_state.document_loaded:
        with st.spinner("Processing PDF..."):
            try:
                # Save uploaded file to temporary location
                with tempfile.NamedTemporaryFile(delete=False, suffix='.pdf') as tmp_file:
                    tmp_file.write(uploaded_file.read())
                    tmp_file_path = tmp_file.name
                
                # Load and chunk the PDF
                st.info("Loading and chunking PDF...")
                loader = create_loader(chunk_size=1000, chunk_overlap=200)
                chunks = loader.load_pdf(tmp_file_path)
                
                st.info(f"Created {len(chunks)} document chunks")
                
                # Build vector store
                st.info("Building vector store...")
                vector_store = FAISSVectorStore(embedding_model_name="all-MiniLM-L6-v2")
                vector_store.add_documents(chunks)
                
                # Store in session state
                st.session_state.vector_store = vector_store
                st.session_state.document_loaded = True
                
                # Clean up temporary file
                os.unlink(tmp_file_path)
                
                st.sidebar.success(f"✅ Document loaded successfully!")
                st.sidebar.info(f"📊 {len(chunks)} chunks indexed")
                
            except Exception as e:
                st.sidebar.error(f"Error processing PDF: {str(e)}")
                st.session_state.document_loaded = False
    else:
        st.sidebar.success("✅ Document loaded")
        stats = st.session_state.vector_store.get_stats()
        st.sidebar.info(f"📊 {stats['num_documents']} chunks indexed")

# Main area for Q&A
st.header("💬 Ask Questions")

if st.session_state.document_loaded:
    # Question input
    question = st.text_input(
        "Enter your question:",
        placeholder="e.g., What is this document about?",
        help="Ask any question about the uploaded document"
    )
    
    # Submit button
    if st.button("Get Answer", type="primary"):
        if question.strip():
            with st.spinner("Generating answer..."):
                try:
                    # Generate answer using QA engine
                    answer = generate_answer(
                        question=question,
                        vector_store=st.session_state.vector_store,
                        top_k=3
                    )
                    
                    # Display answer
                    st.subheader("Answer:")
                    st.write(answer)
                    
                except Exception as e:
                    st.error(f"Error generating answer: {str(e)}")
        else:
            st.warning("Please enter a question")
else:
    st.info("👈 Please upload a PDF document in the sidebar to get started")

# Footer
st.sidebar.markdown("---")
st.sidebar.markdown("**About**")
st.sidebar.write("This app uses agentic RAG to intelligently answer questions from your documents.")
