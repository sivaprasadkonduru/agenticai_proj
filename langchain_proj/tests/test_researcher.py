"""Tests for researcher agent tools."""

import pytest
import datetime
import json
import os
import tempfile
from unittest.mock import patch, Mock

# Import the tools
from agents.researcher import (
    get_current_time,
    calculate,
    save_note,
    retrieve_note,
    create_researcher_agent,
)


class TestGetCurrentTime:
    """Tests for get_current_time tool."""
    
    def test_returns_string(self):
        """Test that get_current_time returns a string."""
        result = get_current_time.invoke({})
        assert isinstance(result, str)
    
    def test_format_is_correct(self):
        """Test that the time format is correct."""
        result = get_current_time.invoke({})
        # Should be in format YYYY-MM-DD HH:MM:SS
        try:
            datetime.datetime.strptime(result, "%Y-%m-%d %H:%M:%S")
        except ValueError:
            pytest.fail(f"Time format is incorrect: {result}")


class TestCalculate:
    """Tests for calculate tool."""
    
    def test_simple_addition(self):
        """Test simple addition."""
        result = calculate.invoke({"expression": "2 + 2"})
        assert result == "4"
    
    def test_multiplication(self):
        """Test multiplication."""
        result = calculate.invoke({"expression": "5 * 3"})
        assert result == "15"
    
    def test_sqrt(self):
        """Test square root."""
        result = calculate.invoke({"expression": "sqrt(16)"})
        assert result == "4.0"
    
    def test_complex_expression(self):
        """Test complex expression."""
        result = calculate.invoke({"expression": "pow(2, 3) + sqrt(9)"})
        assert result == "11.0"
    
    def test_pi_constant(self):
        """Test pi constant access."""
        result = calculate.invoke({"expression": "pi"})
        assert "3.14" in result
    
    def test_invalid_expression(self):
        """Test handling of invalid expression."""
        result = calculate.invoke({"expression": "invalid_func()"})
        assert "Error" in result
    
    def test_division_by_zero(self):
        """Test division by zero handling."""
        result = calculate.invoke({"expression": "1/0"})
        assert "Error" in result


class TestNotes:
    """Tests for save_note and retrieve_note tools."""
    
    def test_save_note(self, tmp_path):
        """Test saving a note."""
        # Test the actual save function
        result = save_note.invoke({"key": "test_key", "content": "test content"})
        assert "saved" in result.lower() or "test_key" in result
    
    def test_retrieve_nonexistent_note(self):
        """Test retrieving a note that doesn't exist."""
        result = retrieve_note.invoke({"key": "nonexistent_key_12345"})
        assert "not found" in result.lower() or "no note" in result.lower()


class TestCreateResearcherAgent:
    """Tests for researcher agent creation."""
    
    @pytest.mark.skipif(not os.environ.get("OPENAI_API_KEY"), reason="OpenAI API key required")
    def test_creates_agent_with_default_llm(self):
        """Test agent creation with default LLM."""
        agent = create_researcher_agent()
        assert agent is not None
    
    @pytest.mark.skipif(not os.environ.get("TAVILY_API_KEY"), reason="Tavily API key required for web search")
    def test_creates_agent_with_custom_llm(self):
        """Test agent creation with custom LLM and web search."""
        mock_llm = Mock()
        mock_llm.bind_tools = Mock(return_value=mock_llm)
        agent = create_researcher_agent(llm=mock_llm)
        assert agent is not None
    
    def test_creates_agent_without_web_search(self):
        """Test agent creation without web search."""
        mock_llm = Mock()
        mock_llm.bind_tools = Mock(return_value=mock_llm)
        with patch('agents.researcher.create_react_agent') as mock_create:
            mock_create.return_value = Mock()
            agent = create_researcher_agent(llm=mock_llm, include_web_search=False)
            assert mock_create.called
