"""
Vector Store for RAG System
Creates embeddings from text chunks and stores them in FAISS for similarity search
"""

from typing import List, Dict, Any, Tuple
import numpy as np
import faiss
import pickle
from pathlib import Path
import logging

from sentence_transformers import SentenceTransformer

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class FAISSVectorStore:
    """Vector store using FAISS for efficient similarity search."""
    
    def __init__(self, embedding_model_name: str = "all-MiniLM-L6-v2"):
        """
        Initialize the vector store with a sentence-transformer model.
        
        Args:
            embedding_model_name: Name of the sentence-transformers model to use
                                 Popular options:
                                 - "all-MiniLM-L6-v2" (384 dim, fast, good quality)
                                 - "all-mpnet-base-v2" (768 dim, slower, better quality)
                                 - "paraphrase-multilingual-MiniLM-L12-v2" (384 dim, multilingual)
        """
        logger.info(f"Loading embedding model: {embedding_model_name}")
        self.embedding_model = SentenceTransformer(embedding_model_name)
        self.embedding_dim = self.embedding_model.get_sentence_embedding_dimension()
        
        # Initialize FAISS index (using L2 distance)
        self.index = faiss.IndexFlatL2(self.embedding_dim)
        
        # Store document chunks and metadata
        self.documents = []  # List of document texts
        self.metadata = []   # List of metadata dicts
        
        logger.info(f"Initialized FAISS vector store with {self.embedding_dim}D embeddings")
    
    def create_embeddings(self, texts: List[str], batch_size: int = 32) -> np.ndarray:
        """
        Create embeddings for a list of texts.
        
        Args:
            texts: List of text strings to embed
            batch_size: Batch size for encoding (larger = faster but more memory)
            
        Returns:
            Numpy array of embeddings (shape: [num_texts, embedding_dim])
        """
        logger.info(f"Creating embeddings for {len(texts)} texts...")
        
        embeddings = self.embedding_model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=True,
            convert_to_numpy=True
        )
        
        logger.info(f"Created embeddings with shape {embeddings.shape}")
        return embeddings
    
    def add_documents(self, chunks: List[Any]) -> None:
        """
        Add document chunks to the vector store.
        
        Args:
            chunks: List of document chunks (LangChain Document objects or dicts)
                   Each chunk should have 'page_content' and 'metadata' attributes/keys
        """
        if not chunks:
            logger.warning("No chunks to add")
            return
        
        # Extract texts and metadata
        texts = []
        metadata = []
        
        for chunk in chunks:
            # Handle LangChain Document objects
            if hasattr(chunk, 'page_content'):
                texts.append(chunk.page_content)
                metadata.append(chunk.metadata if hasattr(chunk, 'metadata') else {})
            # Handle dict-like objects
            elif isinstance(chunk, dict):
                texts.append(chunk.get('page_content', str(chunk)))
                metadata.append(chunk.get('metadata', {}))
            else:
                texts.append(str(chunk))
                metadata.append({})
        
        logger.info(f"Adding {len(texts)} documents to vector store...")
        
        # Create embeddings
        embeddings = self.create_embeddings(texts)
        
        # Add to FAISS index
        self.index.add(embeddings.astype('float32'))
        
        # Store documents and metadata
        self.documents.extend(texts)
        self.metadata.extend(metadata)
        
        logger.info(f"Vector store now contains {len(self.documents)} documents")
    
    def similarity_search(
        self, 
        query: str, 
        k: int = 5
    ) -> List[Dict[str, Any]]:
        """
        Search for the k most similar documents to the query.
        
        Args:
            query: Query string
            k: Number of results to return
            
        Returns:
            List of dicts containing 'content', 'metadata', and 'score'
        """
        if len(self.documents) == 0:
            logger.warning("Vector store is empty")
            return []
        
        # Create query embedding
        query_embedding = self.embedding_model.encode([query], convert_to_numpy=True)
        
        # Search in FAISS
        distances, indices = self.index.search(
            query_embedding.astype('float32'), 
            min(k, len(self.documents))
        )
        
        # Prepare results
        results = []
        for i, (dist, idx) in enumerate(zip(distances[0], indices[0])):
            if idx < len(self.documents):  # Valid index
                results.append({
                    'content': self.documents[idx],
                    'metadata': self.metadata[idx],
                    'score': float(dist),  # Lower is better for L2 distance
                    'rank': i + 1
                })
        
        logger.info(f"Found {len(results)} results for query")
        return results
    
    def save(self, save_dir: str) -> None:
        """
        Save the vector store to disk.
        
        Args:
            save_dir: Directory to save the vector store
        """
        save_path = Path(save_dir)
        save_path.mkdir(parents=True, exist_ok=True)
        
        # Save FAISS index
        faiss.write_index(self.index, str(save_path / "faiss.index"))
        
        # Save documents and metadata
        with open(save_path / "documents.pkl", "wb") as f:
            pickle.dump({
                'documents': self.documents,
                'metadata': self.metadata,
                'embedding_model_name': self.embedding_model.get_sentence_embedding_dimension()
            }, f)
        
        logger.info(f"Saved vector store to {save_dir}")
    
    def load(self, load_dir: str) -> None:
        """
        Load the vector store from disk.
        
        Args:
            load_dir: Directory to load the vector store from
        """
        load_path = Path(load_dir)
        
        # Load FAISS index
        self.index = faiss.read_index(str(load_path / "faiss.index"))
        
        # Load documents and metadata
        with open(load_path / "documents.pkl", "rb") as f:
            data = pickle.load(f)
            self.documents = data['documents']
            self.metadata = data['metadata']
        
        logger.info(f"Loaded vector store from {load_dir}")
        logger.info(f"Vector store contains {len(self.documents)} documents")
    
    def get_stats(self) -> Dict[str, Any]:
        """Get statistics about the vector store."""
        return {
            'num_documents': len(self.documents),
            'embedding_dimension': self.embedding_dim,
            'index_size': self.index.ntotal
        }


