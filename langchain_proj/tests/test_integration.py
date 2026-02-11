"""Integration tests for the multi-agent system."""

import pytest
from unittest.mock import Mock, patch, MagicMock
from langchain_core.messages import HumanMessage, AIMessage


class TestEndToEndWorkflow:
    """End-to-end integration tests."""
    
    @patch('graph.create_researcher_agent')
    @patch('graph.create_coder_agent')
    @patch('graph.create_rag_agent')
    @patch('graph.create_mcp_agent')
    @patch('graph.create_supervisor')
    def test_simple_query_flow(
        self, mock_supervisor, mock_mcp, mock_rag, mock_coder, mock_researcher
    ):
        """Test a simple query through the system."""
        from graph import build_multi_agent_graph
        
        # Setup mocks
        for mock in [mock_researcher, mock_coder, mock_rag, mock_mcp]:
            agent = Mock()
            agent.invoke.return_value = {"messages": [AIMessage(content="Done")]}
            mock.return_value = agent
        
        supervisor = Mock()
        supervisor.invoke.return_value = Mock(next="FINISH")
        mock_supervisor.return_value = supervisor
        
        mock_llm = Mock()
        
        graph = build_multi_agent_graph(llm=mock_llm, enable_memory=False)
        
        result = graph.invoke({
            "messages": [HumanMessage(content="Hello")],
            "next": "",
            "sender": "user"
        })
        
        assert "messages" in result
    
    @patch('graph.create_researcher_agent')
    @patch('graph.create_coder_agent')
    @patch('graph.create_rag_agent')
    @patch('graph.create_mcp_agent')
    @patch('graph.create_supervisor')
    def test_multi_agent_handoff(
        self, mock_supervisor, mock_mcp, mock_rag, mock_coder, mock_researcher
    ):
        """Test handoff between multiple agents."""
        from graph import build_multi_agent_graph
        
        # Setup agent mocks
        researcher_agent = Mock()
        researcher_agent.invoke.return_value = {
            "messages": [AIMessage(content="Research done")]
        }
        mock_researcher.return_value = researcher_agent
        
        coder_agent = Mock()
        coder_agent.invoke.return_value = {
            "messages": [AIMessage(content="Code written")]
        }
        mock_coder.return_value = coder_agent
        
        for mock in [mock_rag, mock_mcp]:
            mock.return_value = Mock()
        
        # Supervisor routes to researcher, then coder, then finishes
        supervisor = Mock()
        call_count = [0]
        def supervisor_route(*args, **kwargs):
            call_count[0] += 1
            if call_count[0] == 1:
                return Mock(next="researcher")
            elif call_count[0] == 2:
                return Mock(next="coder")
            else:
                return Mock(next="FINISH")
        
        supervisor.invoke.side_effect = supervisor_route
        mock_supervisor.return_value = supervisor
        
        mock_llm = Mock()
        
        graph = build_multi_agent_graph(llm=mock_llm, enable_memory=False)
        
        result = graph.invoke({
            "messages": [HumanMessage(content="Research and code")],
            "next": "",
            "sender": "user"
        })
        
        # Both agents should have been called
        assert researcher_agent.invoke.called
        assert coder_agent.invoke.called


class TestToolIntegration:
    """Tests for tool integrations."""
    
    def test_researcher_tools_work_together(self):
        """Test that researcher tools can work together."""
        from agents.researcher import calculate, save_note, retrieve_note
        
        # Calculate something
        calc_result = calculate.invoke({"expression": "10 * 5"})
        assert "50" in calc_result
        
        # Save the result
        save_result = save_note.invoke({
            "key": "calculation_result",
            "content": f"The result is {calc_result}"
        })
        assert "saved" in save_result.lower()
    
    def test_coder_tools_work_together(self):
        """Test that coder tools can work together."""
        from agents.coder import python_repl, analyze_code, write_file
        
        # Write some simple code (avoid recursion which doesn't work well in exec)
        code = """
def add_numbers(a, b):
    return a + b

result = add_numbers(30, 25)
print(result)
"""
        
        # Analyze it
        analysis = analyze_code.invoke({"code": code})
        assert "Analysis" in analysis or "lines" in analysis.lower()
        
        # Run it
        result = python_repl.invoke({"code": code})
        assert "55" in result  # 30 + 25 = 55


class TestMemoryIntegration:
    """Tests for memory integration."""
    
    def test_memory_persists_across_calls(self):
        """Test that memory persists across graph invocations."""
        from memory import ConversationMemory
        
        memory = ConversationMemory()
        
        # First conversation
        memory.add_user_message("What is Python?")
        memory.add_ai_message("Python is a programming language.")
        
        # Second conversation continues
        memory.add_user_message("Tell me more about it.")
        
        messages = memory.get_messages()
        assert len(messages) == 3
        
        # Context should include previous messages
        recent = memory.get_recent_messages(n=2)
        assert len(recent) == 2


class TestErrorHandling:
    """Tests for error handling."""
    
    def test_python_repl_handles_errors(self):
        """Test that python_repl handles errors gracefully."""
        from agents.coder import python_repl
        
        # Division by zero
        result = python_repl.invoke({"code": "x = 1/0"})
        assert "Error" in result
        
        # Undefined variable
        result = python_repl.invoke({"code": "print(undefined_var)"})
        assert "Error" in result
    
    def test_calculate_handles_invalid_input(self):
        """Test that calculate handles invalid input."""
        from agents.researcher import calculate
        
        result = calculate.invoke({"expression": "undefined_function()"})
        assert "Error" in result
    
    def test_file_operations_handle_missing_files(self):
        """Test that file operations handle missing files."""
        from agents.coder import read_file
        
        result = read_file.invoke({"filepath": "nonexistent_file_xyz123.txt"})
        assert "not found" in result.lower() or "error" in result.lower()
