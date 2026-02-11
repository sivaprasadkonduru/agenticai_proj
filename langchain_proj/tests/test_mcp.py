"""Tests for MCP client and MCP agent."""

import pytest
import os
import tempfile
from unittest.mock import Mock, patch, MagicMock, AsyncMock

from mcp_client import (
    MCPServerConfig,
    MCPClient,
    MCPToolWrapper,
    COMMON_MCP_SERVERS,
    MCP_TOOLS,
    mcp_list_servers,
    mcp_filesystem_read,
    mcp_filesystem_write,
    mcp_filesystem_list,
)


class TestMCPServerConfig:
    """Tests for MCPServerConfig dataclass."""
    
    def test_create_config(self):
        """Test creating a server config."""
        config = MCPServerConfig(
            name="test",
            command="python",
            args=["-m", "test_server"]
        )
        assert config.name == "test"
        assert config.command == "python"
        assert config.args == ["-m", "test_server"]
        assert config.env is None
    
    def test_create_config_with_env(self):
        """Test creating a server config with environment variables."""
        config = MCPServerConfig(
            name="test",
            command="python",
            args=[],
            env={"API_KEY": "secret"}
        )
        assert config.env == {"API_KEY": "secret"}


class TestCommonMCPServers:
    """Tests for pre-configured MCP servers."""
    
    def test_filesystem_server_exists(self):
        """Test filesystem server is configured."""
        assert "filesystem" in COMMON_MCP_SERVERS
        config = COMMON_MCP_SERVERS["filesystem"]
        assert config.name == "filesystem"
        assert "filesystem" in config.args[-1] or "/tmp" in config.args[-1]
    
    def test_github_server_exists(self):
        """Test github server is configured."""
        assert "github" in COMMON_MCP_SERVERS
        config = COMMON_MCP_SERVERS["github"]
        assert config.name == "github"
    
    def test_sqlite_server_exists(self):
        """Test sqlite server is configured."""
        assert "sqlite" in COMMON_MCP_SERVERS
        config = COMMON_MCP_SERVERS["sqlite"]
        assert config.name == "sqlite"
    
    def test_brave_search_server_exists(self):
        """Test brave-search server is configured."""
        assert "brave-search" in COMMON_MCP_SERVERS


class TestMCPListServers:
    """Tests for mcp_list_servers tool."""
    
    def test_lists_servers(self):
        """Test that mcp_list_servers returns server list."""
        result = mcp_list_servers.invoke({})
        assert "filesystem" in result
        assert "github" in result
        assert "sqlite" in result


class TestMCPFilesystemRead:
    """Tests for mcp_filesystem_read tool."""
    
    def test_read_existing_file(self, tmp_path):
        """Test reading an existing file."""
        test_file = tmp_path / "test.txt"
        test_file.write_text("Hello, World!")
        
        result = mcp_filesystem_read.invoke({"path": str(test_file)})
        assert result == "Hello, World!"
    
    def test_read_nonexistent_file(self):
        """Test reading a nonexistent file."""
        result = mcp_filesystem_read.invoke({"path": "/nonexistent/path/file.txt"})
        assert "Error" in result


class TestMCPFilesystemWrite:
    """Tests for mcp_filesystem_write tool."""
    
    def test_write_file(self, tmp_path):
        """Test writing to a file."""
        test_file = tmp_path / "output.txt"
        
        result = mcp_filesystem_write.invoke({
            "path": str(test_file),
            "content": "Test content"
        })
        
        assert "success" in result.lower()
        assert test_file.read_text() == "Test content"
    
    def test_write_creates_directory(self, tmp_path):
        """Test that writing creates parent directories."""
        test_file = tmp_path / "subdir" / "nested" / "file.txt"
        
        result = mcp_filesystem_write.invoke({
            "path": str(test_file),
            "content": "Nested content"
        })
        
        assert "success" in result.lower()
        assert test_file.exists()


class TestMCPFilesystemList:
    """Tests for mcp_filesystem_list tool."""
    
    def test_list_directory(self, tmp_path):
        """Test listing a directory."""
        # Create some files
        (tmp_path / "file1.txt").write_text("content1")
        (tmp_path / "file2.txt").write_text("content2")
        (tmp_path / "subdir").mkdir()
        
        result = mcp_filesystem_list.invoke({"directory": str(tmp_path)})
        
        assert "file1.txt" in result
        assert "file2.txt" in result
        assert "subdir" in result
    
    def test_list_empty_directory(self, tmp_path):
        """Test listing an empty directory."""
        empty_dir = tmp_path / "empty"
        empty_dir.mkdir()
        
        result = mcp_filesystem_list.invoke({"directory": str(empty_dir)})
        assert "empty" in result.lower()
    
    def test_list_nonexistent_directory(self):
        """Test listing a nonexistent directory."""
        result = mcp_filesystem_list.invoke({"directory": "/nonexistent/path"})
        assert "Error" in result
    
    def test_shows_file_type_icons(self, tmp_path):
        """Test that file types are shown with icons."""
        (tmp_path / "file.txt").write_text("content")
        (tmp_path / "folder").mkdir()
        
        result = mcp_filesystem_list.invoke({"directory": str(tmp_path)})
        
        assert "📄" in result  # File icon
        assert "📁" in result  # Folder icon


class TestMCPTools:
    """Tests for MCP_TOOLS collection."""
    
    def test_all_tools_present(self):
        """Test that all MCP tools are in the collection."""
        tool_names = [t.name for t in MCP_TOOLS]
        
        assert "mcp_list_servers" in tool_names
        assert "mcp_filesystem_read" in tool_names
        assert "mcp_filesystem_write" in tool_names
        assert "mcp_filesystem_list" in tool_names
    
    def test_tools_have_descriptions(self):
        """Test that all tools have descriptions."""
        for tool in MCP_TOOLS:
            assert tool.description is not None
            assert len(tool.description) > 0


class TestCreateMCPAgent:
    """Tests for MCP agent creation."""
    
    def test_creates_mcp_agent(self):
        """Test MCP agent creation."""
        from agents.mcp_agent import create_mcp_agent
        
        mock_llm = Mock()
        mock_llm.bind_tools = Mock(return_value=mock_llm)
        with patch('agents.mcp_agent.create_react_agent') as mock_create:
            mock_create.return_value = Mock()
            agent = create_mcp_agent(llm=mock_llm)
            assert mock_create.called
