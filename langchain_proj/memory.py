"""Memory implementations for multi-agent system."""

from typing import Optional, List, Dict, Any
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, SystemMessage
from langgraph.checkpoint.memory import MemorySaver

# SqliteSaver is optional - only available in some LangGraph versions
try:
    from langgraph.checkpoint.sqlite import SqliteSaver
    SQLITE_SAVER_AVAILABLE = True
except ImportError:
    try:
        from langgraph.checkpoint.sqlite.aio import SqliteSaver
        SQLITE_SAVER_AVAILABLE = True
    except ImportError:
        SqliteSaver = None
        SQLITE_SAVER_AVAILABLE = False

import sqlite3


def create_memory_saver(memory_type: str = "memory", db_path: str = None) -> Any:
    """
    Create a memory/checkpoint saver for the graph.
    
    Args:
        memory_type: Type of memory - "memory" (in-memory) or "sqlite" (persistent)
        db_path: Path to SQLite database (only for sqlite type)
    
    Returns:
        A checkpoint saver instance
    """
    if memory_type == "sqlite":
        if not SQLITE_SAVER_AVAILABLE:
            print("Warning: SqliteSaver not available, falling back to MemorySaver")
            return MemorySaver()
        if db_path is None:
            db_path = "/tmp/agent_memory.db"
        conn = sqlite3.connect(db_path, check_same_thread=False)
        return SqliteSaver(conn)
    else:
        # In-memory saver (default)
        return MemorySaver()


class ConversationMemory:
    """
    A simple conversation memory that stores messages.
    Useful for maintaining context across agent interactions.
    """
    
    def __init__(self, max_messages: int = 50):
        """
        Initialize conversation memory.
        
        Args:
            max_messages: Maximum number of messages to keep
        """
        self.messages: List[BaseMessage] = []
        self.max_messages = max_messages
        self.metadata: Dict[str, Any] = {}
    
    def add_message(self, message: BaseMessage):
        """Add a message to memory."""
        self.messages.append(message)
        
        # Trim if exceeds max
        if len(self.messages) > self.max_messages:
            # Keep system messages and recent messages
            system_msgs = [m for m in self.messages if isinstance(m, SystemMessage)]
            other_msgs = [m for m in self.messages if not isinstance(m, SystemMessage)]
            
            # Keep last N messages plus system messages
            keep_count = self.max_messages - len(system_msgs)
            self.messages = system_msgs + other_msgs[-keep_count:]
    
    def add_user_message(self, content: str):
        """Add a user message."""
        self.add_message(HumanMessage(content=content))
    
    def add_ai_message(self, content: str, name: str = None):
        """Add an AI message."""
        self.add_message(AIMessage(content=content, name=name))
    
    def get_messages(self) -> List[BaseMessage]:
        """Get all messages."""
        return self.messages.copy()
    
    def get_recent_messages(self, n: int = 10) -> List[BaseMessage]:
        """Get the N most recent messages."""
        return self.messages[-n:]
    
    def clear(self):
        """Clear all messages except system messages."""
        self.messages = [m for m in self.messages if isinstance(m, SystemMessage)]
    
    def get_summary(self) -> str:
        """Get a summary of the conversation."""
        user_count = sum(1 for m in self.messages if isinstance(m, HumanMessage))
        ai_count = sum(1 for m in self.messages if isinstance(m, AIMessage))
        return f"Conversation: {user_count} user messages, {ai_count} AI messages"
    
    def set_metadata(self, key: str, value: Any):
        """Store metadata."""
        self.metadata[key] = value
    
    def get_metadata(self, key: str, default: Any = None) -> Any:
        """Retrieve metadata."""
        return self.metadata.get(key, default)


class SummaryMemory:
    """
    Memory that periodically summarizes older messages to save context space.
    """
    
    def __init__(self, llm, summary_threshold: int = 20):
        """
        Initialize summary memory.
        
        Args:
            llm: Language model to use for summarization
            summary_threshold: Number of messages before summarizing
        """
        self.llm = llm
        self.summary_threshold = summary_threshold
        self.messages: List[BaseMessage] = []
        self.summary: str = ""
    
    def add_message(self, message: BaseMessage):
        """Add a message and summarize if needed."""
        self.messages.append(message)
        
        if len(self.messages) > self.summary_threshold:
            self._summarize()
    
    def _summarize(self):
        """Summarize older messages."""
        # Keep recent messages
        to_summarize = self.messages[:-10]
        self.messages = self.messages[-10:]
        
        if to_summarize:
            # Create summary prompt
            messages_text = "\n".join([
                f"{type(m).__name__}: {m.content[:200]}" 
                for m in to_summarize
            ])
            
            prompt = f"""Summarize this conversation briefly:
{messages_text}

Previous summary: {self.summary if self.summary else 'None'}

Provide a concise summary of key points and decisions made."""
            
            try:
                response = self.llm.invoke(prompt)
                self.summary = response.content
            except Exception:
                # If summarization fails, just keep a simple note
                self.summary = f"Previous conversation with {len(to_summarize)} messages."
    
    def get_context(self) -> List[BaseMessage]:
        """Get messages with summary context."""
        result = []
        
        if self.summary:
            result.append(SystemMessage(content=f"Previous conversation summary: {self.summary}"))
        
        result.extend(self.messages)
        return result


# Factory function for easy memory creation
def get_memory(
    memory_type: str = "conversation",
    llm = None,
    **kwargs
) -> Any:
    """
    Factory function to create memory instances.
    
    Args:
        memory_type: "conversation", "summary", or "checkpoint"
        llm: Language model (required for summary memory)
        **kwargs: Additional arguments for specific memory types
    
    Returns:
        Memory instance
    """
    if memory_type == "conversation":
        return ConversationMemory(**kwargs)
    elif memory_type == "summary":
        if llm is None:
            raise ValueError("LLM required for summary memory")
        return SummaryMemory(llm, **kwargs)
    elif memory_type == "checkpoint":
        return create_memory_saver(**kwargs)
    else:
        raise ValueError(f"Unknown memory type: {memory_type}")
