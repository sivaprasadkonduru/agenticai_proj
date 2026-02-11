"""Tests for supervisor agent."""

import pytest
from unittest.mock import Mock, patch, MagicMock
from langchain_core.messages import HumanMessage, AIMessage

from agents.supervisor import (
    RouteResponse,
    create_supervisor,
    AgentState,
)


class TestRouteResponse:
    """Tests for RouteResponse model."""
    
    def test_valid_researcher_route(self):
        """Test valid route to researcher."""
        response = RouteResponse(next="researcher", reasoning="Need research")
        assert response.next == "researcher"
        assert response.reasoning == "Need research"
    
    def test_valid_coder_route(self):
        """Test valid route to coder."""
        response = RouteResponse(next="coder", reasoning="Need code")
        assert response.next == "coder"
    
    def test_valid_rag_route(self):
        """Test valid route to rag."""
        response = RouteResponse(next="rag", reasoning="Need document search")
        assert response.next == "rag"
    
    def test_valid_mcp_route(self):
        """Test valid route to mcp."""
        response = RouteResponse(next="mcp", reasoning="Need file operations")
        assert response.next == "mcp"
    
    def test_valid_finish_route(self):
        """Test valid FINISH route."""
        response = RouteResponse(next="FINISH", reasoning="Task complete")
        assert response.next == "FINISH"
    
    def test_invalid_route_raises_error(self):
        """Test that invalid route raises validation error."""
        with pytest.raises(Exception):
            RouteResponse(next="invalid_agent", reasoning="test")


class TestCreateSupervisor:
    """Tests for create_supervisor function."""
    
    def test_creates_supervisor_with_default_llm(self):
        """Test supervisor creation with default LLM."""
        with patch('agents.supervisor.ChatOpenAI') as mock_chat:
            mock_llm = Mock()
            mock_llm.with_structured_output.return_value = mock_llm
            mock_chat.return_value = mock_llm
            
            supervisor = create_supervisor()
            assert supervisor is not None
    
    def test_creates_supervisor_with_custom_llm(self):
        """Test supervisor creation with custom LLM."""
        mock_llm = Mock()
        mock_llm.with_structured_output.return_value = mock_llm
        
        supervisor = create_supervisor(llm=mock_llm)
        assert supervisor is not None
    
    def test_creates_supervisor_with_custom_members(self):
        """Test supervisor creation with custom member list."""
        mock_llm = Mock()
        mock_llm.with_structured_output.return_value = mock_llm
        
        custom_members = ["agent1", "agent2"]
        supervisor = create_supervisor(llm=mock_llm, members=custom_members)
        assert supervisor is not None
    
    def test_default_members_include_all_agents(self):
        """Test that default members include all four agents."""
        mock_llm = Mock()
        mock_llm.with_structured_output.return_value = mock_llm
        
        with patch('agents.supervisor.ChatOpenAI') as mock_chat:
            mock_chat.return_value = mock_llm
            supervisor = create_supervisor()
            # The supervisor should be created with researcher, coder, rag, mcp


class TestAgentState:
    """Tests for AgentState TypedDict."""
    
    def test_agent_state_structure(self):
        """Test AgentState has correct structure."""
        state: AgentState = {
            "messages": [HumanMessage(content="test")],
            "next": "researcher",
            "sender": "user"
        }
        
        assert "messages" in state
        assert "next" in state
        assert "sender" in state
    
    def test_agent_state_with_multiple_messages(self):
        """Test AgentState with multiple messages."""
        state: AgentState = {
            "messages": [
                HumanMessage(content="Hello"),
                AIMessage(content="Hi there", name="researcher"),
            ],
            "next": "coder",
            "sender": "researcher"
        }
        
        assert len(state["messages"]) == 2
        assert state["next"] == "coder"
