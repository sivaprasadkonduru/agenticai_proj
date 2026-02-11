"""MCP Agent for interacting with MCP servers."""

from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
from langgraph.prebuilt import create_react_agent

# Import MCP tools
from mcp_client import MCP_TOOLS, mcp_list_servers, mcp_filesystem_read, mcp_filesystem_write, mcp_filesystem_list


def create_mcp_agent(llm: ChatOpenAI = None):
    """
    Create an MCP agent for interacting with MCP servers.
    
    Args:
        llm: The language model to use
    
    Returns:
        An MCP agent with filesystem and server tools
    """
    if llm is None:
        llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    
    tools = MCP_TOOLS
    
    system_prompt = """You are an MCP (Model Context Protocol) specialist with access to external tools and services.

## Your Capabilities:
1. **Filesystem Operations** - Read, write, and list files
2. **Server Management** - List and interact with MCP servers
3. **Data Integration** - Connect to external data sources

## Available MCP Servers:
- filesystem: Read/write files on the system
- github: Interact with GitHub repositories  
- sqlite: Query SQLite databases
- brave-search: Web search via Brave

## Tool Usage:
- Use `mcp_list_servers` to see available servers
- Use `mcp_filesystem_read` to read file contents
- Use `mcp_filesystem_write` to write files
- Use `mcp_filesystem_list` to list directory contents

## Guidelines:
- Always verify paths before file operations
- Handle errors gracefully
- Report operation results clearly
- Use appropriate tools for each task

Help users interact with external systems through MCP!"""

    agent = create_react_agent(
        model=llm,
        tools=tools,
        prompt=system_prompt
    )
    
    return agent
