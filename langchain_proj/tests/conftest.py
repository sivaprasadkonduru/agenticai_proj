"""Pytest configuration and shared fixtures."""

import pytest
import os
import tempfile
from unittest.mock import Mock, MagicMock
from langchain_core.messages import HumanMessage, AIMessage


@pytest.fixture
def mock_llm():
    """Create a mock LLM for testing."""
    mock = Mock()
    mock.invoke.return_value = AIMessage(content="Test response")
    mock.with_structured_output.return_value = mock
    mock.bind_tools.return_value = mock
    return mock


@pytest.fixture
def temp_dir():
    """Create a temporary directory for tests."""
    with tempfile.TemporaryDirectory() as tmpdir:
        yield tmpdir


@pytest.fixture
def sample_messages():
    """Create sample messages for testing."""
    return [
        HumanMessage(content="Hello"),
        AIMessage(content="Hi there!", name="assistant"),
    ]


@pytest.fixture
def mock_agent():
    """Create a mock agent for testing."""
    agent = Mock()
    agent.invoke.return_value = {
        "messages": [AIMessage(content="Agent response")]
    }
    return agent


@pytest.fixture
def mock_supervisor():
    """Create a mock supervisor for testing."""
    supervisor = Mock()
    supervisor.invoke.return_value = Mock(next="FINISH")
    return supervisor


@pytest.fixture
def sample_state():
    """Create a sample AgentState for testing."""
    return {
        "messages": [HumanMessage(content="Test query")],
        "next": "",
        "sender": "user"
    }


# Skip markers for tests requiring API keys
requires_openai = pytest.mark.skipif(
    not os.environ.get("OPENAI_API_KEY"),
    reason="OpenAI API key required"
)

requires_tavily = pytest.mark.skipif(
    not os.environ.get("TAVILY_API_KEY"),
    reason="Tavily API key required"
)

# Test categories
slow = pytest.mark.slow
integration = pytest.mark.integration
