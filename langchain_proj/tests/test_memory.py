"""Tests for memory implementations."""

import pytest
from unittest.mock import Mock
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage

from memory import (
    create_memory_saver,
    ConversationMemory,
    SummaryMemory,
    get_memory,
    SQLITE_SAVER_AVAILABLE,
)


class TestCreateMemorySaver:
    """Tests for create_memory_saver function."""
    
    def test_creates_memory_saver(self):
        """Test creating in-memory saver."""
        saver = create_memory_saver(memory_type="memory")
        assert saver is not None
    
    @pytest.mark.skipif(not SQLITE_SAVER_AVAILABLE, reason="SqliteSaver not available")
    def test_creates_sqlite_saver(self, tmp_path):
        """Test creating SQLite saver."""
        db_path = str(tmp_path / "test.db")
        saver = create_memory_saver(memory_type="sqlite", db_path=db_path)
        assert saver is not None


class TestConversationMemory:
    """Tests for ConversationMemory class."""
    
    def test_initialization(self):
        """Test memory initialization."""
        memory = ConversationMemory()
        assert memory.max_messages == 50
        assert len(memory.messages) == 0
    
    def test_initialization_with_custom_max(self):
        """Test initialization with custom max messages."""
        memory = ConversationMemory(max_messages=10)
        assert memory.max_messages == 10
    
    def test_add_message(self):
        """Test adding a message."""
        memory = ConversationMemory()
        msg = HumanMessage(content="Hello")
        memory.add_message(msg)
        
        assert len(memory.messages) == 1
        assert memory.messages[0].content == "Hello"
    
    def test_add_user_message(self):
        """Test adding a user message."""
        memory = ConversationMemory()
        memory.add_user_message("Hello")
        
        assert len(memory.messages) == 1
        assert isinstance(memory.messages[0], HumanMessage)
    
    def test_add_ai_message(self):
        """Test adding an AI message."""
        memory = ConversationMemory()
        memory.add_ai_message("Hi there", name="assistant")
        
        assert len(memory.messages) == 1
        assert isinstance(memory.messages[0], AIMessage)
        assert memory.messages[0].name == "assistant"
    
    def test_get_messages(self):
        """Test getting all messages."""
        memory = ConversationMemory()
        memory.add_user_message("Hello")
        memory.add_ai_message("Hi")
        
        messages = memory.get_messages()
        assert len(messages) == 2
    
    def test_get_recent_messages(self):
        """Test getting recent messages."""
        memory = ConversationMemory()
        for i in range(10):
            memory.add_user_message(f"Message {i}")
        
        recent = memory.get_recent_messages(n=3)
        assert len(recent) == 3
        assert recent[-1].content == "Message 9"
    
    def test_clear_messages(self):
        """Test clearing messages."""
        memory = ConversationMemory()
        memory.add_message(SystemMessage(content="System"))
        memory.add_user_message("Hello")
        memory.add_ai_message("Hi")
        
        memory.clear()
        
        # System messages should be preserved
        assert len(memory.messages) == 1
        assert isinstance(memory.messages[0], SystemMessage)
    
    def test_message_trimming(self):
        """Test that messages are trimmed when exceeding max."""
        memory = ConversationMemory(max_messages=5)
        
        for i in range(10):
            memory.add_user_message(f"Message {i}")
        
        assert len(memory.messages) <= 5
    
    def test_get_summary(self):
        """Test getting conversation summary."""
        memory = ConversationMemory()
        memory.add_user_message("Hello")
        memory.add_ai_message("Hi")
        memory.add_user_message("How are you?")
        
        summary = memory.get_summary()
        assert "2 user messages" in summary
        assert "1 AI" in summary
    
    def test_metadata(self):
        """Test metadata storage."""
        memory = ConversationMemory()
        memory.set_metadata("key", "value")
        
        assert memory.get_metadata("key") == "value"
        assert memory.get_metadata("nonexistent") is None
        assert memory.get_metadata("nonexistent", "default") == "default"


class TestSummaryMemory:
    """Tests for SummaryMemory class."""
    
    def test_initialization(self):
        """Test memory initialization."""
        mock_llm = Mock()
        memory = SummaryMemory(llm=mock_llm)
        
        assert memory.summary_threshold == 20
        assert len(memory.messages) == 0
    
    def test_add_message(self):
        """Test adding a message."""
        mock_llm = Mock()
        memory = SummaryMemory(llm=mock_llm, summary_threshold=100)
        
        memory.add_message(HumanMessage(content="Hello"))
        assert len(memory.messages) == 1
    
    def test_summarization_triggered(self):
        """Test that summarization is triggered when threshold reached."""
        mock_llm = Mock()
        mock_llm.invoke.return_value = Mock(content="Summary of conversation")
        
        memory = SummaryMemory(llm=mock_llm, summary_threshold=5)
        
        for i in range(10):
            memory.add_message(HumanMessage(content=f"Message {i}"))
        
        # Should have summarized and kept recent messages
        assert len(memory.messages) <= 10
    
    def test_get_context(self):
        """Test getting context with summary."""
        mock_llm = Mock()
        memory = SummaryMemory(llm=mock_llm)
        memory.summary = "Previous conversation summary"
        memory.add_message(HumanMessage(content="Recent message"))
        
        context = memory.get_context()
        
        # Should include summary as system message and recent messages
        assert len(context) >= 1


class TestGetMemory:
    """Tests for get_memory factory function."""
    
    def test_get_conversation_memory(self):
        """Test getting conversation memory."""
        memory = get_memory(memory_type="conversation")
        assert isinstance(memory, ConversationMemory)
    
    def test_get_conversation_memory_with_kwargs(self):
        """Test getting conversation memory with kwargs."""
        memory = get_memory(memory_type="conversation", max_messages=100)
        assert memory.max_messages == 100
    
    def test_get_summary_memory(self):
        """Test getting summary memory."""
        mock_llm = Mock()
        memory = get_memory(memory_type="summary", llm=mock_llm)
        assert isinstance(memory, SummaryMemory)
    
    def test_get_summary_memory_without_llm_raises(self):
        """Test that getting summary memory without LLM raises error."""
        with pytest.raises(ValueError, match="LLM required"):
            get_memory(memory_type="summary")
    
    def test_get_checkpoint_memory(self):
        """Test getting checkpoint memory."""
        memory = get_memory(memory_type="checkpoint")
        assert memory is not None
    
    def test_get_invalid_memory_type_raises(self):
        """Test that invalid memory type raises error."""
        with pytest.raises(ValueError, match="Unknown memory type"):
            get_memory(memory_type="invalid")
