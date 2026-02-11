"""Researcher agent with tools and memory support."""

from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
from langgraph.prebuilt import create_react_agent
import datetime
import json

# Optional: Import Tavily for web search capabilities
try:
    from langchain_community.tools.tavily_search import TavilySearchResults
    TAVILY_AVAILABLE = True
except ImportError:
    TAVILY_AVAILABLE = False


# ============================================
# RESEARCHER TOOLS
# ============================================

@tool
def get_current_time() -> str:
    """Get the current date and time. Useful for time-sensitive queries."""
    return datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


@tool
def calculate(expression: str) -> str:
    """
    Evaluate a mathematical expression safely.
    
    Args:
        expression: A mathematical expression like "2 + 2" or "sqrt(16)"
    
    Returns:
        The result of the calculation
    """
    import math
    
    allowed_names = {
        "abs": abs, "round": round, "min": min, "max": max,
        "sum": sum, "pow": pow, "sqrt": math.sqrt,
        "sin": math.sin, "cos": math.cos, "tan": math.tan,
        "log": math.log, "log10": math.log10, "exp": math.exp,
        "pi": math.pi, "e": math.e
    }
    
    try:
        result = eval(expression, {"__builtins__": {}}, allowed_names)
        return str(result)
    except Exception as e:
        return f"Error: {str(e)}"


@tool
def save_note(key: str, content: str) -> str:
    """
    Save a note for later retrieval. Useful for storing intermediate findings.
    
    Args:
        key: A unique identifier for the note
        content: The content to save
    
    Returns:
        Confirmation message
    """
    notes_file = "/tmp/agent_notes.json"
    try:
        try:
            with open(notes_file, "r") as f:
                notes = json.load(f)
        except FileNotFoundError:
            notes = {}
        
        notes[key] = {
            "content": content,
            "timestamp": datetime.datetime.now().isoformat()
        }
        
        with open(notes_file, "w") as f:
            json.dump(notes, f, indent=2)
        
        return f"Note saved with key: {key}"
    except Exception as e:
        return f"Error saving note: {str(e)}"


@tool
def retrieve_note(key: str) -> str:
    """
    Retrieve a previously saved note.
    
    Args:
        key: The identifier of the note to retrieve
    
    Returns:
        The saved content or an error message
    """
    notes_file = "/tmp/agent_notes.json"
    try:
        with open(notes_file, "r") as f:
            notes = json.load(f)
        
        if key in notes:
            return f"Content: {notes[key]['content']}\nSaved at: {notes[key]['timestamp']}"
        else:
            return f"No note found with key: {key}"
    except FileNotFoundError:
        return "No notes have been saved yet."
    except Exception as e:
        return f"Error retrieving note: {str(e)}"


def create_researcher_agent(llm: ChatOpenAI = None, include_web_search: bool = True):
    """
    Create a researcher agent with tools.
    
    Args:
        llm: The language model to use
        include_web_search: Whether to include Tavily web search
    
    Returns:
        A researcher agent with tools
    """
    if llm is None:
        llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    
    # Collect tools
    tools = [get_current_time, calculate, save_note, retrieve_note]
    
    if include_web_search and TAVILY_AVAILABLE:
        search_tool = TavilySearchResults(max_results=3)
        tools.append(search_tool)
    
    # System prompt
    system_prompt = """You are a research specialist with access to powerful tools.

## Your Capabilities:
1. **Web Search** - Search the internet for current information (if available)
2. **Calculator** - Perform mathematical calculations
3. **Time** - Get current date and time
4. **Notes** - Save and retrieve notes for later reference

## Guidelines:
- Break down complex research into steps
- Use tools proactively to gather information
- Save important findings as notes for other agents
- Always verify information when possible
- Cite sources when using web search results

## Tool Usage:
- Use `get_current_time` for time-sensitive queries
- Use `calculate` for any mathematical operations
- Use `save_note` to store key findings
- Use `retrieve_note` to access previously saved information

Be thorough but concise in your research."""

    # Create the agent using LangGraph's prebuilt function
    agent = create_react_agent(
        model=llm,
        tools=tools,
        prompt=system_prompt
    )
    
    return agent


def researcher_node(state, agent):
    """
    Node function for the researcher agent in the graph.
    
    Args:
        state: The current state of the conversation
        agent: The researcher agent
    
    Returns:
        Updated state with the researcher's response
    """
    result = agent.invoke(state)
    return {
        "messages": result["messages"],
        "sender": "researcher"
    }
