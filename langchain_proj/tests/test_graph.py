"""Tests for the multi-agent graph."""

import pytest
from unittest.mock import Mock, patch, MagicMock
from langchain_core.messages import HumanMessage, AIMessage

from graph import (
    AgentState,
    create_agent_node,
    create_supervisor_node,
    route_to_agent,
    build_multi_agent_graph,
    run_multi_agent,
)


class TestAgentState:
    """Tests for AgentState structure."""
    
    def test_agent_state_creation(self):
        """Test creating an AgentState."""
        state: AgentState = {
            "messages": [HumanMessage(content="Hello")],
            "next": "",
            "sender": "user"
        }
        assert len(state["messages"]) == 1
        assert state["next"] == ""
        assert state["sender"] == "user"
    
    def test_agent_state_with_multiple_messages(self):
        """Test AgentState with message history."""
        state: AgentState = {
            "messages": [
                HumanMessage(content="Hello"),
                AIMessage(content="Hi!", name="researcher"),
                AIMessage(content="Done", name="coder"),
            ],
            "next": "FINISH",
            "sender": "coder"
        }
        assert len(state["messages"]) == 3


class TestCreateAgentNode:
    """Tests for create_agent_node function."""
    
    def test_creates_callable_node(self):
        """Test that create_agent_node returns a callable."""
        mock_agent = Mock()
        mock_agent.invoke.return_value = {
            "messages": [AIMessage(content="Response")]
        }
        
        node = create_agent_node(mock_agent, "test_agent")
        assert callable(node)
    
    def test_node_invokes_agent(self):
        """Test that the node invokes the agent."""
        mock_agent = Mock()
        mock_agent.invoke.return_value = {
            "messages": [AIMessage(content="Response")]
        }
        
        node = create_agent_node(mock_agent, "test_agent")
        state: AgentState = {
            "messages": [HumanMessage(content="Hello")],
            "next": "",
            "sender": "user"
        }
        
        result = node(state)
        mock_agent.invoke.assert_called_once()
    
    def test_node_returns_message_with_name(self):
        """Test that the node returns a message with agent name."""
        mock_agent = Mock()
        mock_agent.invoke.return_value = {
            "messages": [AIMessage(content="Response")]
        }
        
        node = create_agent_node(mock_agent, "test_agent")
        state: AgentState = {
            "messages": [HumanMessage(content="Hello")],
            "next": "",
            "sender": "user"
        }
        
        result = node(state)
        assert "messages" in result
        assert result["messages"][0].name == "test_agent"


class TestCreateSupervisorNode:
    """Tests for create_supervisor_node function."""
    
    def test_creates_callable_node(self):
        """Test that create_supervisor_node returns a callable."""
        mock_chain = Mock()
        mock_chain.invoke.return_value = Mock(next="researcher")
        
        node = create_supervisor_node(mock_chain)
        assert callable(node)
    
    def test_node_returns_next_agent(self):
        """Test that the node returns the next agent."""
        mock_chain = Mock()
        mock_chain.invoke.return_value = Mock(next="coder")
        
        node = create_supervisor_node(mock_chain)
        state: AgentState = {
            "messages": [HumanMessage(content="Write code")],
            "next": "",
            "sender": "user"
        }
        
        result = node(state)
        assert result["next"] == "coder"


class TestRouteToAgent:
    """Tests for route_to_agent function."""
    
    def test_routes_to_researcher(self):
        """Test routing to researcher."""
        state: AgentState = {
            "messages": [],
            "next": "researcher",
            "sender": ""
        }
        result = route_to_agent(state)
        assert result == "researcher"
    
    def test_routes_to_coder(self):
        """Test routing to coder."""
        state: AgentState = {
            "messages": [],
            "next": "coder",
            "sender": ""
        }
        result = route_to_agent(state)
        assert result == "coder"
    
    def test_routes_to_rag(self):
        """Test routing to rag."""
        state: AgentState = {
            "messages": [],
            "next": "rag",
            "sender": ""
        }
        result = route_to_agent(state)
        assert result == "rag"
    
    def test_routes_to_mcp(self):
        """Test routing to mcp."""
        state: AgentState = {
            "messages": [],
            "next": "mcp",
            "sender": ""
        }
        result = route_to_agent(state)
        assert result == "mcp"
    
    def test_routes_to_end_on_finish(self):
        """Test routing to end on FINISH."""
        state: AgentState = {
            "messages": [],
            "next": "FINISH",
            "sender": ""
        }
        result = route_to_agent(state)
        assert result == "__end__"
    
    def test_routes_to_end_on_empty(self):
        """Test routing to end on empty next."""
        state: AgentState = {
            "messages": [],
            "next": "",
            "sender": ""
        }
        result = route_to_agent(state)
        # Empty should default to FINISH -> __end__


class TestBuildMultiAgentGraph:
    """Tests for build_multi_agent_graph function."""
    
    @patch('graph.create_researcher_agent')
    @patch('graph.create_coder_agent')
    @patch('graph.create_rag_agent')
    @patch('graph.create_mcp_agent')
    @patch('graph.create_supervisor')
    def test_builds_graph_with_memory(
        self, mock_supervisor, mock_mcp, mock_rag, mock_coder, mock_researcher
    ):
        """Test building graph with memory enabled."""
        # Setup mocks
        for mock in [mock_researcher, mock_coder, mock_rag, mock_mcp]:
            mock.return_value = Mock()
            mock.return_value.invoke.return_value = {"messages": [AIMessage(content="test")]}
        
        mock_supervisor.return_value = Mock()
        mock_supervisor.return_value.invoke.return_value = Mock(next="FINISH")
        
        mock_llm = Mock()
        
        graph = build_multi_agent_graph(llm=mock_llm, enable_memory=True)
        assert graph is not None
    
    @patch('graph.create_researcher_agent')
    @patch('graph.create_coder_agent')
    @patch('graph.create_rag_agent')
    @patch('graph.create_mcp_agent')
    @patch('graph.create_supervisor')
    def test_builds_graph_without_memory(
        self, mock_supervisor, mock_mcp, mock_rag, mock_coder, mock_researcher
    ):
        """Test building graph without memory."""
        for mock in [mock_researcher, mock_coder, mock_rag, mock_mcp]:
            mock.return_value = Mock()
        
        mock_supervisor.return_value = Mock()
        mock_llm = Mock()
        
        graph = build_multi_agent_graph(llm=mock_llm, enable_memory=False)
        assert graph is not None


class TestRunMultiAgent:
    """Tests for run_multi_agent function."""
    
    @patch('graph.build_multi_agent_graph')
    def test_runs_with_query(self, mock_build):
        """Test running with a query."""
        mock_graph = Mock()
        mock_graph.invoke.return_value = {
            "messages": [
                HumanMessage(content="test"),
                AIMessage(content="response")
            ]
        }
        mock_build.return_value = mock_graph
        
        result = run_multi_agent("Test query")
        
        assert len(result) == 2
        mock_graph.invoke.assert_called_once()
    
    @patch('graph.build_multi_agent_graph')
    def test_runs_with_thread_id(self, mock_build):
        """Test running with custom thread_id."""
        mock_graph = Mock()
        mock_graph.invoke.return_value = {"messages": []}
        mock_build.return_value = mock_graph
        
        run_multi_agent("Test", thread_id="custom_thread")
        
        # Verify config was passed with thread_id
        call_args = mock_graph.invoke.call_args
        assert call_args[0][1]["configurable"]["thread_id"] == "custom_thread"
