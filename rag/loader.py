"""
PDF Document Loader for RAG System
Loads PDF documents and splits them into chunks for vector embedding
"""

from typing import List, Optional
from pathlib import Path
import logging

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader, DirectoryLoader

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class PDFDocumentLoader:
    """Loads PDF documents and splits them into chunks for vector embeddings."""
    
    def __init__(
        self, 
        chunk_size: int = 1000, 
        chunk_overlap: int = 200,
        separators: Optional[List[str]] = None
    ):
        """
        Initialize the PDF document loader.
        
        Args:
            chunk_size: Maximum size of each text chunk (in characters)
            chunk_overlap: Number of characters to overlap between chunks
            separators: List of separators for splitting text (default: [\n\n, \n, " ", ""])
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        
        # Default separators prioritize paragraph and sentence boundaries
        if separators is None:
            separators = ["\n\n", "\n", " ", ""]
        
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=separators,
            length_function=len,
        )
        
        logger.info(
            f"Initialized PDFDocumentLoader with chunk_size={chunk_size}, "
            f"chunk_overlap={chunk_overlap}"
        )
    
    def load_pdf(self, file_path: str) -> List:
        """
        Load a single PDF file and split it into chunks.
        
        Args:
            file_path: Path to the PDF file
            
        Returns:
            List of Document objects with text chunks and metadata
        """
        try:
            # Validate file exists
            path = Path(file_path)
            if not path.exists():
                raise FileNotFoundError(f"PDF file not found: {file_path}")
            
            if not path.suffix.lower() == '.pdf':
                raise ValueError(f"File is not a PDF: {file_path}")
            
            # Load PDF
            logger.info(f"Loading PDF: {file_path}")
            loader = PyPDFLoader(file_path)
            documents = loader.load()
            
            logger.info(f"Loaded {len(documents)} pages from {file_path}")
            
            # Split documents into chunks
            chunks = self.text_splitter.split_documents(documents)
            
            logger.info(f"Split into {len(chunks)} chunks")
            
            return chunks
            
        except Exception as e:
            logger.error(f"Error loading PDF {file_path}: {str(e)}")
            raise
    
    def load_directory(
        self, 
        directory_path: str, 
        glob_pattern: str = "**/*.pdf",
        show_progress: bool = True
    ) -> List:
        """
        Load all PDF files from a directory and split them into chunks.
        
        Args:
            directory_path: Path to directory containing PDF files
            glob_pattern: Glob pattern to match PDF files (default: **/*.pdf)
            show_progress: Whether to show loading progress
            
        Returns:
            List of Document objects with text chunks and metadata
        """
        try:
            # Validate directory exists
            path = Path(directory_path)
            if not path.exists():
                raise FileNotFoundError(f"Directory not found: {directory_path}")
            
            if not path.is_dir():
                raise ValueError(f"Path is not a directory: {directory_path}")
            
            # Load all PDFs from directory
            logger.info(f"Loading PDFs from directory: {directory_path}")
            logger.info(f"Using glob pattern: {glob_pattern}")
            
            loader = DirectoryLoader(
                directory_path,
                glob=glob_pattern,
                loader_cls=PyPDFLoader,
                show_progress=show_progress,
                use_multithreading=True
            )
            
            documents = loader.load()
            logger.info(f"Loaded {len(documents)} pages from directory")
            
            # Split documents into chunks
            chunks = self.text_splitter.split_documents(documents)
            
            logger.info(f"Split into {len(chunks)} chunks")
            
            return chunks
            
        except Exception as e:
            logger.error(f"Error loading directory {directory_path}: {str(e)}")
            raise
    
    def load_multiple_pdfs(self, file_paths: List[str]) -> List:
        """
        Load multiple PDF files and split them into chunks.
        
        Args:
            file_paths: List of paths to PDF files
            
        Returns:
            List of Document objects with text chunks and metadata
        """
        all_chunks = []
        
        for file_path in file_paths:
            try:
                chunks = self.load_pdf(file_path)
                all_chunks.extend(chunks)
            except Exception as e:
                logger.warning(f"Skipping {file_path} due to error: {str(e)}")
                continue
        
        logger.info(f"Loaded total of {len(all_chunks)} chunks from {len(file_paths)} files")
        
        return all_chunks


def create_loader(
    chunk_size: int = 1000,
    chunk_overlap: int = 200
) -> PDFDocumentLoader:
    """
    Factory function to create a PDFDocumentLoader instance.
    
    Args:
        chunk_size: Maximum size of each text chunk
        chunk_overlap: Number of characters to overlap between chunks
        
    Returns:
        PDFDocumentLoader instance
    """
    return PDFDocumentLoader(chunk_size=chunk_size, chunk_overlap=chunk_overlap)


# Example usage
if __name__ == "__main__":
    # Create loader
    loader = create_loader(chunk_size=1000, chunk_overlap=200)
    
    # Example 1: Load a single PDF
    # chunks = loader.load_pdf("path/to/document.pdf")
    # print(f"Loaded {len(chunks)} chunks")
    
    # Example 2: Load all PDFs from a directory
    # chunks = loader.load_directory("path/to/documents/")
    # print(f"Loaded {len(chunks)} chunks")
    
    # Example 3: Load specific PDF files
    # file_paths = ["doc1.pdf", "doc2.pdf", "doc3.pdf"]
    # chunks = loader.load_multiple_pdfs(file_paths)
    # print(f"Loaded {len(chunks)} chunks")
    
    print("PDFDocumentLoader ready to use!")
