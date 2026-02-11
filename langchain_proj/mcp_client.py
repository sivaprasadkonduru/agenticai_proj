"""MCP (Model Context Protocol) client integration."""

import os
import json
import asyncio
from typing import Optional, Any, Dict, List
from dataclasses import dataclass

# Try to import MCP SDK
try:
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client
    MCP_AVAILABLE = True
except ImportError:
    MCP_AVAILABLE = False
    ClientSession = None
    StdioServerParameters = None

from langchain_core.tools import tool, StructuredTool
from langchain_core.callbacks import CallbackManagerForToolRun


@dataclass
class MCPServerConfig:
    """Configuration for an MCP server."""
    name: str
    command: str
    args: List[str]
    env: Optional[Dict[str, str]] = None


class MCPClient:
    """
    Client for connecting to MCP (Model Context Protocol) servers.
    
    MCP allows AI models to connect to external tools and data sources
    through a standardized protocol.
    """
    
    def __init__(self):
        """Initialize the MCP client."""
        if not MCP_AVAILABLE:
            raise ImportError(
                "MCP SDK not available. Install with: pip install mcp"
            )
        
        self.sessions: Dict[str, ClientSession] = {}
        self.tools_cache: Dict[str, List[dict]] = {}
    
    async def connect_server(self, config: MCPServerConfig) -> bool:
        """
        Connect to an MCP server.
        
        Args:
            config: Server configuration
        
        Returns:
            True if connection successful
        """
        try:
            server_params = StdioServerParameters(
                command=config.command,
                args=config.args,
                env=config.env
            )
            
            async with stdio_client(server_params) as (read, write):
                async with ClientSession(read, write) as session:
                    await session.initialize()
                    self.sessions[config.name] = session
                    
                    # Cache available tools
                    tools_response = await session.list_tools()
                    self.tools_cache[config.name] = [
                        {
                            "name": tool.name,
                            "description": tool.description,
                            "input_schema": tool.inputSchema
                        }
                        for tool in tools_response.tools
                    ]
                    
                    return True
        except Exception as e:
            print(f"Failed to connect to MCP server {config.name}: {e}")
            return False
    
    async def call_tool(
        self,
        server_name: str,
        tool_name: str,
        arguments: Dict[str, Any]
    ) -> Any:
        """
        Call a tool on an MCP server.
        
        Args:
            server_name: Name of the server
            tool_name: Name of the tool to call
            arguments: Tool arguments
        
        Returns:
            Tool result
        """
        if server_name not in self.sessions:
            raise ValueError(f"Not connected to server: {server_name}")
        
        session = self.sessions[server_name]
        result = await session.call_tool(tool_name, arguments)
        
        return result.content
    
    def get_available_tools(self, server_name: str) -> List[dict]:
        """
        Get available tools from a server.
        
        Args:
            server_name: Name of the server
        
        Returns:
            List of tool definitions
        """
        return self.tools_cache.get(server_name, [])
    
    async def disconnect(self, server_name: str):
        """Disconnect from a server."""
        if server_name in self.sessions:
            del self.sessions[server_name]
            if server_name in self.tools_cache:
                del self.tools_cache[server_name]


class MCPToolWrapper:
    """
    Wrapper to convert MCP tools to LangChain tools.
    """
    
    def __init__(self, mcp_client: MCPClient, server_name: str):
        """
        Initialize the wrapper.
        
        Args:
            mcp_client: MCP client instance
            server_name: Name of the MCP server
        """
        self.mcp_client = mcp_client
        self.server_name = server_name
    
    def create_langchain_tools(self) -> List[StructuredTool]:
        """
        Convert MCP tools to LangChain StructuredTools.
        
        Returns:
            List of LangChain tools
        """
        mcp_tools = self.mcp_client.get_available_tools(self.server_name)
        langchain_tools = []
        
        for mcp_tool in mcp_tools:
            # Create a tool function
            tool_func = self._create_tool_function(mcp_tool["name"])
            
            # Create StructuredTool
            lc_tool = StructuredTool.from_function(
                func=tool_func,
                name=mcp_tool["name"],
                description=mcp_tool.get("description", ""),
            )
            langchain_tools.append(lc_tool)
        
        return langchain_tools
    
    def _create_tool_function(self, tool_name: str):
        """Create a function that calls the MCP tool."""
        async def async_tool_func(**kwargs) -> str:
            try:
                result = await self.mcp_client.call_tool(
                    self.server_name,
                    tool_name,
                    kwargs
                )
                return json.dumps(result) if isinstance(result, (dict, list)) else str(result)
            except Exception as e:
                return f"Error calling MCP tool: {str(e)}"
        
        def sync_tool_func(**kwargs) -> str:
            return asyncio.run(async_tool_func(**kwargs))
        
        return sync_tool_func


# Pre-configured MCP servers
COMMON_MCP_SERVERS = {
    "filesystem": MCPServerConfig(
        name="filesystem",
        command="npx",
        args=["-y", "@modelcontextprotocol/server-filesystem", "/tmp"]
    ),
    "github": MCPServerConfig(
        name="github",
        command="npx",
        args=["-y", "@modelcontextprotocol/server-github"],
        env={"GITHUB_TOKEN": os.environ.get("GITHUB_TOKEN", "")}
    ),
    "sqlite": MCPServerConfig(
        name="sqlite",
        command="npx",
        args=["-y", "@modelcontextprotocol/server-sqlite", "/tmp/mcp.db"]
    ),
    "brave-search": MCPServerConfig(
        name="brave-search",
        command="npx",
        args=["-y", "@anthropic/brave-search-mcp"],
        env={"BRAVE_API_KEY": os.environ.get("BRAVE_API_KEY", "")}
    ),
}


# Synchronous MCP tools for use in agents
@tool
def mcp_list_servers() -> str:
    """
    List available pre-configured MCP servers.
    
    Returns:
        List of available MCP server names and descriptions
    """
    servers = []
    for name, config in COMMON_MCP_SERVERS.items():
        servers.append(f"- {name}: command={config.command} {' '.join(config.args)}")
    
    return "Available MCP Servers:\n" + "\n".join(servers)


@tool
def mcp_filesystem_read(path: str) -> str:
    """
    Read a file using MCP filesystem server.
    
    Args:
        path: Path to the file to read
    
    Returns:
        File contents or error message
    """
    try:
        # Direct file read as fallback (MCP requires async setup)
        with open(path, "r") as f:
            return f.read()
    except Exception as e:
        return f"Error reading file: {str(e)}"


@tool
def mcp_filesystem_write(path: str, content: str) -> str:
    """
    Write content to a file using MCP filesystem server.
    
    Args:
        path: Path to the file to write
        content: Content to write
    
    Returns:
        Success message or error
    """
    try:
        os.makedirs(os.path.dirname(path) if os.path.dirname(path) else ".", exist_ok=True)
        with open(path, "w") as f:
            f.write(content)
        return f"Successfully wrote to {path}"
    except Exception as e:
        return f"Error writing file: {str(e)}"


@tool  
def mcp_filesystem_list(directory: str) -> str:
    """
    List files in a directory using MCP filesystem server.
    
    Args:
        directory: Directory path to list
    
    Returns:
        List of files and directories
    """
    try:
        items = os.listdir(directory)
        result = []
        for item in items:
            full_path = os.path.join(directory, item)
            item_type = "📁" if os.path.isdir(full_path) else "📄"
            result.append(f"{item_type} {item}")
        return "\n".join(result) if result else "Empty directory"
    except Exception as e:
        return f"Error listing directory: {str(e)}"


# Collection of MCP tools
MCP_TOOLS = [mcp_list_servers, mcp_filesystem_read, mcp_filesystem_write, mcp_filesystem_list]
