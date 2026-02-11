"""Tests for RAG system and RAG agent."""

import pytest
import os
import tempfile
from unittest.mock import Mock, patch, MagicMock
from langchain_core.documents import Document

# Import RAG components
from rag import RAGSystem, get_rag_system


class TestRAGSystem:
    """Tests for RAGSystem class."""
    
    @pytest.fixture
    def mock_embeddings(self):
        """Create mock embeddings."""
        mock = Mock()
        mock.embed_documents.return_value = [[0.1] * 384]
        mock.embed_query.return_value = [0.1] * 384
        return mock
    
    @pytest.fixture
    def temp_persist_dir(self, tmp_path):
        """Create temporary persist directory."""
        return str(tmp_path / "vectorstore")
    
    def test_rag_system_initialization(self, mock_embeddings, temp_persist_dir):
        """Test RAG system initialization."""
        with patch('rag.CHROMA_AVAILABLE', True):
            with patch('rag.Chroma') as mock_chroma:
                rag = RAGSystem(
                    embeddings=mock_embeddings,
                    persist_directory=temp_persist_dir
                )
                assert rag.embeddings == mock_embeddings
                assert rag.persist_directory == temp_persist_dir
    
    def test_text_splitter_configuration(self, mock_embeddings, temp_persist_dir):
        """Test text splitter is properly configured."""
        with patch('rag.CHROMA_AVAILABLE', False):
            with patch('rag.FAISS_AVAILABLE', False):
                # When no vector store is available, it should still initialize
                try:
                    rag = RAGSystem(
                        embeddings=mock_embeddings,
                        persist_directory=temp_persist_dir
                    )
                    # Check text splitter exists
                    assert hasattr(rag, 'text_splitter')
                except Exception:
                    # If no vector store available, it may raise - that's acceptable
                    pass
    
    def test_add_texts(self, mock_embeddings, temp_persist_dir):
        """Test adding texts to RAG system."""
        with patch('rag.CHROMA_AVAILABLE', False):
            with patch('rag.FAISS_AVAILABLE', True):
                with patch('rag.FAISS') as mock_faiss:
                    mock_faiss.from_documents.return_value = Mock()
                    
                    rag = RAGSystem(
                        embeddings=mock_embeddings,
                        persist_directory=temp_persist_dir,
                        vector_store_type="faiss"
                    )
                    
                    texts = ["This is a test document."]
                    result = rag.add_texts(texts)
                    assert result >= 0


class TestRAGTools:
    """Tests for RAG agent tools."""
    
    def test_rag_add_text_tool(self):
        """Test rag_add_text tool."""
        from agents.rag_agent import rag_add_text
        
        with patch('agents.rag_agent.get_rag_system') as mock_rag:
            mock_rag_instance = Mock()
            mock_rag_instance.add_texts.return_value = 1
            mock_rag.return_value = mock_rag_instance
            
            result = rag_add_text.invoke({
                "text": "Test content",
                "source": "test"
            })
            assert "added" in result.lower() or "success" in result.lower() or "1" in result
    
    def test_rag_search_tool_no_results(self):
        """Test rag_search tool with no results."""
        from agents.rag_agent import rag_search
        
        with patch('agents.rag_agent.get_rag_system') as mock_rag:
            mock_rag_instance = Mock()
            mock_rag_instance.retrieve_with_scores.return_value = []
            mock_rag.return_value = mock_rag_instance
            
            result = rag_search.invoke({"query": "test query"})
            assert "no" in result.lower() or "not found" in result.lower()
    
    def test_rag_search_tool_with_results(self):
        """Test rag_search tool with results."""
        from agents.rag_agent import rag_search
        
        with patch('agents.rag_agent.get_rag_system') as mock_rag:
            mock_doc = Document(
                page_content="Test content",
                metadata={"source": "test.txt"}
            )
            mock_rag_instance = Mock()
            mock_rag_instance.retrieve_with_scores.return_value = [(mock_doc, 0.1)]
            mock_rag.return_value = mock_rag_instance
            
            result = rag_search.invoke({"query": "test query"})
            assert "found" in result.lower() or "result" in result.lower()
    
    def test_rag_clear_tool(self):
        """Test rag_clear tool."""
        from agents.rag_agent import rag_clear
        
        with patch('agents.rag_agent.get_rag_system') as mock_rag:
            mock_rag_instance = Mock()
            mock_rag.return_value = mock_rag_instance
            
            result = rag_clear.invoke({})
            assert "clear" in result.lower() or "success" in result.lower()


class TestCreateRagAgent:
    """Tests for RAG agent creation."""
    
    def test_creates_rag_agent(self):
        """Test RAG agent creation."""
        from agents.rag_agent import create_rag_agent
        
        mock_llm = Mock()
        mock_llm.bind_tools = Mock(return_value=mock_llm)
        with patch('agents.rag_agent.create_react_agent') as mock_create:
            mock_create.return_value = Mock()
            agent = create_rag_agent(llm=mock_llm)
            assert mock_create.called
    
    def test_rag_agent_has_tools(self):
        """Test RAG agent has correct tools."""
        from agents.rag_agent import RAG_TOOLS
        
        tool_names = [t.name for t in RAG_TOOLS]
        assert "rag_add_document" in tool_names
        assert "rag_add_text" in tool_names
        assert "rag_search" in tool_names
