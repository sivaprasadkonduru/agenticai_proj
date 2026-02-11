"""RAG Agent for document retrieval and question answering."""

from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
from langgraph.prebuilt import create_react_agent

# Import RAG system
try:
    from rag import get_rag_system, RAGSystem
    RAG_AVAILABLE = True
except ImportError:
    RAG_AVAILABLE = False


# ============================================
# RAG TOOLS
# ============================================

@tool
def rag_add_document(file_path: str) -> str:
    """
    Add a document to the knowledge base for later retrieval.
    Supports PDF, TXT, and Markdown files.
    
    Args:
        file_path: Path to the document file
    
    Returns:
        Confirmation message with number of chunks added
    """
    if not RAG_AVAILABLE:
        return "RAG system not available. Install required dependencies."
    
    try:
        rag = get_rag_system()
        documents = rag.load_document(file_path)
        num_chunks = rag.add_documents(documents)
        return f"✅ Added document: {file_path} ({num_chunks} chunks indexed)"
    except Exception as e:
        return f"Error adding document: {str(e)}"


@tool
def rag_add_text(text: str, source: str = "user_input") -> str:
    """
    Add raw text to the knowledge base.
    
    Args:
        text: The text content to add
        source: Source identifier for the text
    
    Returns:
        Confirmation message
    """
    if not RAG_AVAILABLE:
        return "RAG system not available."
    
    try:
        rag = get_rag_system()
        num_added = rag.add_texts([text], [{"source": source}])
        return f"✅ Added text to knowledge base ({num_added} chunks)"
    except Exception as e:
        return f"Error adding text: {str(e)}"


@tool
def rag_search(query: str, num_results: int = 4) -> str:
    """
    Search the knowledge base for relevant information.
    
    Args:
        query: The search query
        num_results: Number of results to return (default: 4)
    
    Returns:
        Relevant document excerpts with sources
    """
    if not RAG_AVAILABLE:
        return "RAG system not available."
    
    try:
        rag = get_rag_system()
        results = rag.retrieve_with_scores(query, k=num_results)
        
        if not results:
            return "No relevant documents found in the knowledge base."
        
        output = [f"📚 Found {len(results)} relevant excerpts:\n"]
        
        for i, (doc, score) in enumerate(results, 1):
            source = doc.metadata.get("source", "Unknown")
            content = doc.page_content[:500]
            if len(doc.page_content) > 500:
                content += "..."
            
            output.append(f"\n--- Result {i} (relevance: {1-score:.2f}) ---")
            output.append(f"Source: {source}")
            output.append(f"Content: {content}")
        
        return "\n".join(output)
    except Exception as e:
        return f"Error searching: {str(e)}"


@tool
def rag_add_directory(directory_path: str, file_pattern: str = "**/*.txt") -> str:
    """
    Add all matching documents from a directory to the knowledge base.
    
    Args:
        directory_path: Path to the directory
        file_pattern: Glob pattern for files (default: **/*.txt)
    
    Returns:
        Confirmation message
    """
    if not RAG_AVAILABLE:
        return "RAG system not available."
    
    try:
        rag = get_rag_system()
        documents = rag.load_directory(directory_path, glob=file_pattern)
        num_chunks = rag.add_documents(documents)
        return f"✅ Added {len(documents)} documents ({num_chunks} chunks indexed)"
    except Exception as e:
        return f"Error adding directory: {str(e)}"


@tool
def rag_clear() -> str:
    """
    Clear all documents from the knowledge base.
    
    Returns:
        Confirmation message
    """
    if not RAG_AVAILABLE:
        return "RAG system not available."
    
    try:
        rag = get_rag_system()
        rag.delete_collection()
        return "✅ Knowledge base cleared"
    except Exception as e:
        return f"Error clearing: {str(e)}"


# Collection of RAG tools
RAG_TOOLS = [rag_add_document, rag_add_text, rag_search, rag_add_directory, rag_clear]


def create_rag_agent(llm: ChatOpenAI = None):
    """
    Create a RAG agent for document retrieval and Q&A.
    
    Args:
        llm: The language model to use
    
    Returns:
        A RAG agent with retrieval tools
    """
    if llm is None:
        llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    
    tools = RAG_TOOLS
    
    system_prompt = """You are a knowledge management specialist with RAG (Retrieval-Augmented Generation) capabilities.

## Your Capabilities:
1. **Add Documents** - Index PDF, TXT, and Markdown files
2. **Add Text** - Add raw text to the knowledge base
3. **Search** - Find relevant information from indexed documents
4. **Manage** - Clear or organize the knowledge base

## Guidelines:
- Always search the knowledge base before answering questions about indexed content
- When adding documents, confirm successful indexing
- Provide accurate citations from retrieved documents
- If no relevant results found, say so clearly

## Tool Usage:
- Use `rag_add_document` to index a file
- Use `rag_add_text` to add text snippets
- Use `rag_search` to find relevant information
- Use `rag_add_directory` to index multiple files
- Use `rag_clear` to reset the knowledge base

Always base your answers on retrieved information when available!"""

    agent = create_react_agent(
        model=llm,
        tools=tools,
        prompt=system_prompt
    )
    
    return agent
