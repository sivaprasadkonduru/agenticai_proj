"""RAG (Retrieval-Augmented Generation) module for document retrieval."""

import os
from typing import List, Optional, Any
from pathlib import Path

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Try to import vector stores
try:
    from langchain_community.vectorstores import Chroma
    CHROMA_AVAILABLE = True
except ImportError:
    CHROMA_AVAILABLE = False

try:
    from langchain_community.vectorstores import FAISS
    FAISS_AVAILABLE = True
except ImportError:
    FAISS_AVAILABLE = False

# Try to import embeddings
try:
    from langchain_openai import OpenAIEmbeddings
    OPENAI_EMBEDDINGS_AVAILABLE = True
except ImportError:
    OPENAI_EMBEDDINGS_AVAILABLE = False

# Try to import document loaders
try:
    from langchain_community.document_loaders import (
        TextLoader,
        PyPDFLoader,
        DirectoryLoader,
        UnstructuredMarkdownLoader,
    )
    LOADERS_AVAILABLE = True
except ImportError:
    LOADERS_AVAILABLE = False


class RAGSystem:
    """
    A RAG system for document retrieval and question answering.
    
    Supports:
    - Multiple document formats (PDF, TXT, MD)
    - ChromaDB or FAISS vector stores
    - OpenAI embeddings
    """
    
    def __init__(
        self,
        embeddings: Optional[Embeddings] = None,
        vector_store_type: str = "chroma",
        persist_directory: str = "/tmp/rag_vectorstore",
        collection_name: str = "documents"
    ):
        """
        Initialize the RAG system.
        
        Args:
            embeddings: Embedding model to use
            vector_store_type: "chroma" or "faiss"
            persist_directory: Directory to persist vector store
            collection_name: Name of the collection
        """
        self.persist_directory = persist_directory
        self.collection_name = collection_name
        self.vector_store_type = vector_store_type
        
        # Initialize embeddings
        if embeddings is None and OPENAI_EMBEDDINGS_AVAILABLE:
            self.embeddings = OpenAIEmbeddings()
        else:
            self.embeddings = embeddings
        
        # Initialize text splitter
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
            length_function=len,
        )
        
        # Initialize vector store
        self.vector_store = None
        self._load_or_create_vector_store()
    
    def _load_or_create_vector_store(self):
        """Load existing vector store or create a new one."""
        if self.vector_store_type == "chroma" and CHROMA_AVAILABLE:
            self.vector_store = Chroma(
                collection_name=self.collection_name,
                embedding_function=self.embeddings,
                persist_directory=self.persist_directory
            )
        elif self.vector_store_type == "faiss" and FAISS_AVAILABLE:
            faiss_path = os.path.join(self.persist_directory, "faiss_index")
            if os.path.exists(faiss_path):
                self.vector_store = FAISS.load_local(
                    faiss_path,
                    self.embeddings,
                    allow_dangerous_deserialization=True
                )
            else:
                # Create empty FAISS store - will be populated on first add
                self.vector_store = None
    
    def load_document(self, file_path: str) -> List[Document]:
        """
        Load a document from file.
        
        Args:
            file_path: Path to the document
        
        Returns:
            List of Document objects
        """
        if not LOADERS_AVAILABLE:
            raise ImportError("Document loaders not available. Install langchain-community.")
        
        path = Path(file_path)
        extension = path.suffix.lower()
        
        if extension == ".pdf":
            loader = PyPDFLoader(file_path)
        elif extension == ".md":
            loader = UnstructuredMarkdownLoader(file_path)
        elif extension == ".txt":
            loader = TextLoader(file_path)
        else:
            # Default to text loader
            loader = TextLoader(file_path)
        
        documents = loader.load()
        return documents
    
    def load_directory(self, directory_path: str, glob: str = "**/*.*") -> List[Document]:
        """
        Load all documents from a directory.
        
        Args:
            directory_path: Path to directory
            glob: Glob pattern for files
        
        Returns:
            List of Document objects
        """
        if not LOADERS_AVAILABLE:
            raise ImportError("Document loaders not available.")
        
        loader = DirectoryLoader(
            directory_path,
            glob=glob,
            show_progress=True
        )
        return loader.load()
    
    def add_documents(self, documents: List[Document]) -> int:
        """
        Add documents to the vector store.
        
        Args:
            documents: List of documents to add
        
        Returns:
            Number of chunks added
        """
        # Split documents into chunks
        chunks = self.text_splitter.split_documents(documents)
        
        if self.vector_store is None:
            # Create new vector store with documents
            if self.vector_store_type == "faiss" and FAISS_AVAILABLE:
                self.vector_store = FAISS.from_documents(chunks, self.embeddings)
                # Save FAISS index
                faiss_path = os.path.join(self.persist_directory, "faiss_index")
                os.makedirs(self.persist_directory, exist_ok=True)
                self.vector_store.save_local(faiss_path)
            elif self.vector_store_type == "chroma" and CHROMA_AVAILABLE:
                self.vector_store = Chroma.from_documents(
                    chunks,
                    self.embeddings,
                    collection_name=self.collection_name,
                    persist_directory=self.persist_directory
                )
        else:
            # Add to existing vector store
            self.vector_store.add_documents(chunks)
            
            # Persist if FAISS
            if self.vector_store_type == "faiss" and FAISS_AVAILABLE:
                faiss_path = os.path.join(self.persist_directory, "faiss_index")
                self.vector_store.save_local(faiss_path)
        
        return len(chunks)
    
    def add_texts(self, texts: List[str], metadatas: Optional[List[dict]] = None) -> int:
        """
        Add raw texts to the vector store.
        
        Args:
            texts: List of text strings
            metadatas: Optional metadata for each text
        
        Returns:
            Number of texts added
        """
        documents = [
            Document(page_content=text, metadata=meta or {})
            for text, meta in zip(texts, metadatas or [{}] * len(texts))
        ]
        return self.add_documents(documents)
    
    def retrieve(self, query: str, k: int = 4) -> List[Document]:
        """
        Retrieve relevant documents for a query.
        
        Args:
            query: Search query
            k: Number of documents to retrieve
        
        Returns:
            List of relevant documents
        """
        if self.vector_store is None:
            return []
        
        return self.vector_store.similarity_search(query, k=k)
    
    def retrieve_with_scores(self, query: str, k: int = 4) -> List[tuple]:
        """
        Retrieve documents with relevance scores.
        
        Args:
            query: Search query
            k: Number of documents to retrieve
        
        Returns:
            List of (document, score) tuples
        """
        if self.vector_store is None:
            return []
        
        return self.vector_store.similarity_search_with_score(query, k=k)
    
    def as_retriever(self, search_kwargs: Optional[dict] = None):
        """
        Get a retriever interface for the vector store.
        
        Args:
            search_kwargs: Search parameters
        
        Returns:
            A retriever object
        """
        if self.vector_store is None:
            raise ValueError("Vector store not initialized. Add documents first.")
        
        return self.vector_store.as_retriever(
            search_kwargs=search_kwargs or {"k": 4}
        )
    
    def delete_collection(self):
        """Delete all documents from the collection."""
        if self.vector_store_type == "chroma" and CHROMA_AVAILABLE:
            self.vector_store.delete_collection()
            self._load_or_create_vector_store()
        elif self.vector_store_type == "faiss":
            import shutil
            faiss_path = os.path.join(self.persist_directory, "faiss_index")
            if os.path.exists(faiss_path):
                shutil.rmtree(faiss_path)
            self.vector_store = None


# Global RAG instance for sharing across agents
_rag_instance: Optional[RAGSystem] = None


def get_rag_system(
    vector_store_type: str = "chroma",
    persist_directory: str = "/tmp/rag_vectorstore"
) -> RAGSystem:
    """
    Get or create a global RAG system instance.
    
    Args:
        vector_store_type: Type of vector store
        persist_directory: Directory to persist data
    
    Returns:
        RAGSystem instance
    """
    global _rag_instance
    
    if _rag_instance is None:
        _rag_instance = RAGSystem(
            vector_store_type=vector_store_type,
            persist_directory=persist_directory
        )
    
    return _rag_instance
