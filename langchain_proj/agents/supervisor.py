"""Supervisor agent that coordinates the multi-agent workflow."""

from typing import Literal, TypedDict, Annotated, Sequence
import operator

from langchain_openai import ChatOpenAI
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from pydantic import BaseModel, Field


class RouteResponse(BaseModel):
    """Schema for supervisor routing decisions."""
    next: Literal["researcher", "coder", "rag", "mcp", "FINISH"] = Field(
        description="The next agent to route to, or FINISH if the task is complete"
    )
    reasoning: str = Field(
        description="Brief explanation for the routing decision"
    )


def create_supervisor(llm: ChatOpenAI = None, members: list[str] = None):
    """
    Create a supervisor that routes tasks to appropriate agents.
    
    Args:
        llm: The language model to use. Defaults to GPT-4.
        members: List of team member names.
    
    Returns:
        A supervisor chain that can route to different agents.
    """
    if llm is None:
        llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    
    if members is None:
        members = ["researcher", "coder", "rag", "mcp"]
    
    options = members + ["FINISH"]
    
    system_prompt = f"""You are a supervisor managing a team of specialized agents: {members}.

Your role is to:
1. Analyze the user's request and conversation history
2. Determine which agent is best suited for the current task
3. Route the task to the appropriate agent
4. Decide when the task is complete

Agent Capabilities:
- **researcher**: Excels at gathering information, web search, calculations, and note-taking
- **coder**: Expert at writing code, debugging, code analysis, and file operations
- **rag**: Specialist in document indexing, knowledge base management, and retrieval-augmented Q&A
- **mcp**: Expert at filesystem operations, external tool integrations, and MCP server interactions

Routing Guidelines:
- Route to 'researcher' for: web search, information gathering, calculations, research tasks
- Route to 'coder' for: writing code, debugging, code explanation, Python execution
- Route to 'rag' for: document indexing, searching knowledge base, Q&A over documents
- Route to 'mcp' for: file system operations, external tool usage, MCP server interactions
- Choose 'FINISH' when: the user's request has been fully addressed

Consider the conversation history to avoid redundant work. If an agent has already completed their part, move to the next agent or FINISH."""

    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        MessagesPlaceholder(variable_name="messages"),
        ("human", "Based on the conversation above, who should act next? Choose from: {options}")
    ])
    
    # Create a structured output chain
    supervisor_chain = prompt | llm.with_structured_output(RouteResponse)
    
    return supervisor_chain


class AgentState(TypedDict):
    """State that is passed between agents in the graph."""
    messages: Annotated[Sequence[BaseMessage], operator.add]
    next: str
    sender: str


def supervisor_node(state: AgentState, supervisor_chain) -> dict:
    """
    Node function for the supervisor in the graph.
    
    Args:
        state: The current state of the conversation
        supervisor_chain: The supervisor chain
    
    Returns:
        Updated state with routing decision
    """
    result = supervisor_chain.invoke({
        "messages": state["messages"],
        "options": ["researcher", "coder", "FINISH"]
    })
    
    return {"next": result.next}
