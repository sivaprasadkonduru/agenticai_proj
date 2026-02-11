"""Unit tests for the multi-agent system."""

import pytest
import os
import json
import tempfile
from unittest.mock import Mock, patch, MagicMock
from langchain_core.messages import HumanMessage, AIMessage


# ============================================
# Test fixtures
# ============================================

@pytest.fixture
def mock_llm():
    """Create a mock LLM for testing."""
    mock = Mock()
    mock.invoke.return_value = AIMessage(content="Test response")
    mock.with_structured_output.return_value = mock
    return mock


@pytest.fixture
def temp_dir():
    """Create a temporary directory for tests."""
    with tempfile.TemporaryDirectory() as tmpdir:
        yield tmpdir


@pytest.fixture
def sample_documents():
    """Create sample documents for RAG testing."""
    return [
        {"content": "Python is a programming language.", "source": "doc1"},
        {"content": "Machine learning is a subset of AI.", "source": "doc2"},
        {"content": "LangChain is a framework for LLM applications.", "source": "doc3"},
    ]
