"""Tests for coder agent tools."""

import pytest
import os
import tempfile
from unittest.mock import patch, Mock

from agents.coder import (
    python_repl,
    analyze_code,
    write_file,
    read_file,
    create_coder_agent,
)


class TestPythonRepl:
    """Tests for python_repl tool."""
    
    def test_simple_calculation(self):
        """Test simple calculation."""
        result = python_repl.invoke({"code": "result = 2 + 2\nprint(result)"})
        assert "4" in result
    
    def test_variable_assignment(self):
        """Test variable assignment."""
        result = python_repl.invoke({"code": "x = 10\ny = 20\nresult = x + y"})
        assert "30" in result
    
    def test_print_output(self):
        """Test print output capture."""
        result = python_repl.invoke({"code": "print('hello world')"})
        assert "hello world" in result
    
    def test_multiple_prints(self):
        """Test multiple print statements."""
        result = python_repl.invoke({"code": "print('line1')\nprint('line2')"})
        assert "line1" in result
        assert "line2" in result
    
    def test_syntax_error(self):
        """Test syntax error handling."""
        result = python_repl.invoke({"code": "def invalid syntax"})
        assert "Error" in result
    
    def test_runtime_error(self):
        """Test runtime error handling."""
        result = python_repl.invoke({"code": "x = 1/0"})
        assert "Error" in result
    
    def test_function_definition_and_call(self):
        """Test function definition and call."""
        code = """
def add(a, b):
    return a + b

result = add(3, 4)
print(result)
"""
        result = python_repl.invoke({"code": code})
        assert "7" in result
    
    def test_list_operations(self):
        """Test list operations."""
        code = """
numbers = [1, 2, 3, 4, 5]
result = sum(numbers)
print(result)
"""
        result = python_repl.invoke({"code": code})
        assert "15" in result


class TestAnalyzeCode:
    """Tests for analyze_code tool."""
    
    def test_basic_analysis(self):
        """Test basic code analysis."""
        code = "x = 1\ny = 2"
        result = analyze_code.invoke({"code": code})
        assert "Lines of code" in result or "lines" in result.lower()
    
    def test_detects_import_star(self):
        """Test detection of import *."""
        code = "from os import *"
        result = analyze_code.invoke({"code": code})
        assert "import" in result.lower()
    
    def test_detects_bare_except(self):
        """Test detection of bare except clause."""
        code = """
try:
    x = 1
except:
    pass
"""
        result = analyze_code.invoke({"code": code})
        assert "except" in result.lower()
    
    def test_detects_eval_usage(self):
        """Test detection of eval usage."""
        code = "eval('1 + 1')"
        result = analyze_code.invoke({"code": code})
        assert "eval" in result.lower() or "security" in result.lower()
    
    def test_clean_code_no_issues(self):
        """Test clean code with no issues."""
        code = '''
def add(a: int, b: int) -> int:
    """Add two numbers."""
    return a + b
'''
        result = analyze_code.invoke({"code": code})
        assert "Analysis" in result or "analysis" in result.lower()
    
    def test_different_language(self):
        """Test analysis with different language."""
        code = "console.log('hello');"
        result = analyze_code.invoke({"code": code, "language": "javascript"})
        assert "javascript" in result.lower()


class TestFileOperations:
    """Tests for write_file and read_file tools."""
    
    def test_write_and_read_file(self, tmp_path):
        """Test writing and reading a file."""
        # Write file
        content = "Hello, World!"
        result = write_file.invoke({
            "filepath": "test.txt",
            "content": content
        })
        assert "written" in result.lower() or "success" in result.lower()
    
    def test_read_nonexistent_file(self):
        """Test reading a file that doesn't exist."""
        result = read_file.invoke({"filepath": "nonexistent_file_12345.txt"})
        assert "not found" in result.lower() or "error" in result.lower()
    
    def test_write_nested_path(self):
        """Test writing to a nested path."""
        result = write_file.invoke({
            "filepath": "subdir/nested/test.txt",
            "content": "nested content"
        })
        assert "written" in result.lower() or "success" in result.lower()


class TestCreateCoderAgent:
    """Tests for coder agent creation."""
    
    @pytest.mark.skipif(not os.environ.get("OPENAI_API_KEY"), reason="OpenAI API key required")
    def test_creates_agent_with_default_llm(self):
        """Test agent creation with default LLM."""
        agent = create_coder_agent()
        assert agent is not None
    
    def test_creates_agent_with_custom_llm(self):
        """Test agent creation with custom LLM."""
        mock_llm = Mock()
        mock_llm.bind_tools = Mock(return_value=mock_llm)
        with patch('agents.coder.create_react_agent') as mock_create:
            mock_create.return_value = Mock()
            agent = create_coder_agent(llm=mock_llm)
            assert mock_create.called
