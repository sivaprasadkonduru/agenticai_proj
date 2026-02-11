"""Multi-agent graph with memory, RAG, and MCP support."""

from typing import Literal, TypedDict, Annotated, Sequence
import operator

from langchain_openai import ChatOpenAI
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage
from langgraph.graph import StateGraph, END, START
from langgraph.checkpoint.memory import MemorySaver

from agents.researcher import create_researcher_agent
from agents.coder import create_coder_agent
from agents.supervisor import create_supervisor
from agents.rag_agent import create_rag_agent
from agents.mcp_agent import create_mcp_agent


class AgentState(TypedDict):
    """State passed between agents."""
    messages: Annotated[Sequence[BaseMessage], operator.add]
    next: str
    sender: str


def create_agent_node(agent, name: str):
    """
    Create a node function for an agent.
    
    Args:
        agent: The agent to wrap
        name: The name of the agent
    
    Returns:
        A function that can be used as a node in the graph
    """
    def node(state: AgentState) -> dict:
        # Invoke the agent with current messages
        result = agent.invoke({"messages": state["messages"]})
        
        # Extract the last message from the agent
        last_message = result["messages"][-1]
        
        # Create an AI message with the agent's name
        ai_message = AIMessage(
            content=last_message.content,
            name=name
        )
        
        return {
            "messages": [ai_message],
            "sender": name
        }
    
    return node


def create_supervisor_node(supervisor_chain):
    """
    Create a node function for the supervisor.
    
    Args:
        supervisor_chain: The supervisor chain
    
    Returns:
        A function that can be used as a node in the graph
    """
    def node(state: AgentState) -> dict:
        result = supervisor_chain.invoke({
            "messages": state["messages"],
            "options": ["researcher", "coder", "rag", "mcp", "FINISH"]
        })
        return {"next": result.next}
    
    return node


def route_to_agent(state: AgentState) -> Literal["researcher", "coder", "rag", "mcp", "__end__"]:
    """
    Route to the next agent based on supervisor decision.
    
    Args:
        state: The current state
    
    Returns:
        The name of the next node to route to
    """
    next_agent = state.get("next", "FINISH")
    if next_agent == "FINISH":
        return "__end__"
    return next_agent


def build_multi_agent_graph(llm: ChatOpenAI = None, enable_memory: bool = True):
    """
    Build the multi-agent workflow graph with optional memory.
    
    Args:
        llm: The language model to use for all agents
        enable_memory: Whether to enable conversation memory (default: True)
    
    Returns:
        A compiled LangGraph workflow with memory support
    """
    if llm is None:
        llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    
    # Create agents
    researcher_agent = create_researcher_agent(llm)
    coder_agent = create_coder_agent(llm)
    rag_agent = create_rag_agent(llm)
    mcp_agent = create_mcp_agent(llm)
    supervisor_chain = create_supervisor(llm)
    
    # Create the state graph
    workflow = StateGraph(AgentState)
    
    # Add nodes
    workflow.add_node("supervisor", create_supervisor_node(supervisor_chain))
    workflow.add_node("researcher", create_agent_node(researcher_agent, "researcher"))
    workflow.add_node("coder", create_agent_node(coder_agent, "coder"))
    workflow.add_node("rag", create_agent_node(rag_agent, "rag"))
    workflow.add_node("mcp", create_agent_node(mcp_agent, "mcp"))
    
    # Add edges
    # Start with supervisor
    workflow.add_edge(START, "supervisor")
    
    # Supervisor routes to agents or ends
    workflow.add_conditional_edges(
        "supervisor",
        route_to_agent,
        {
            "researcher": "researcher",
            "coder": "coder",
            "rag": "rag",
            "mcp": "mcp",
            "__end__": END
        }
    )
    
    # Agents always go back to supervisor
    workflow.add_edge("researcher", "supervisor")
    workflow.add_edge("coder", "supervisor")
    workflow.add_edge("rag", "supervisor")
    workflow.add_edge("mcp", "supervisor")
    
    # Compile with or without memory
    if enable_memory:
        memory = MemorySaver()
        compiled_graph = workflow.compile(checkpointer=memory)
    else:
        compiled_graph = workflow.compile()
    
    return compiled_graph


def run_multi_agent(
    query: str, 
    llm: ChatOpenAI = None,
    thread_id: str = "default",
    enable_memory: bool = True
) -> list[BaseMessage]:
    """
    Run the multi-agent workflow with a query.
    
    Args:
        query: The user's query
        llm: The language model to use
        thread_id: Thread ID for memory (enables conversation continuity)
        enable_memory: Whether to use memory
    
    Returns:
        List of messages from the conversation
    """
    graph = build_multi_agent_graph(llm, enable_memory=enable_memory)
    
    # Initial state
    initial_state = {
        "messages": [HumanMessage(content=query)],
        "next": "",
        "sender": "user"
    }
    
    # Config with thread_id for memory
    config = {"configurable": {"thread_id": thread_id}}
    
    # Run the graph
    result = graph.invoke(initial_state, config)
    
    return result["messages"]


# Example usage with memory
if __name__ == "__main__":
    from dotenv import load_dotenv
    load_dotenv()
    
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    graph = build_multi_agent_graph(llm, enable_memory=True)
    
    # Same thread_id maintains conversation history
    thread_id = "user_session_123"
    config = {"configurable": {"thread_id": thread_id}}
    
    # First query
    result1 = graph.invoke(
        {"messages": [HumanMessage(content="Research Python best practices")],
         "next": "", "sender": "user"},
        config
    )
    print("Query 1 complete")
    
    # Second query - remembers previous context!
    result2 = graph.invoke(
        {"messages": [HumanMessage(content="Now write code following those practices")],
         "next": "", "sender": "user"},
        config
    )
    print("Query 2 complete - with memory from Query 1!")
