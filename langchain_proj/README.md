# Multi-Agent System with LangGraph & LangChain

A modular multi-agent system using LangGraph for orchestration and LangChain for agent creation. Features RAG (Retrieval-Augmented Generation) and MCP (Model Context Protocol) integrations.

## Architecture

```
                         ┌─────────────┐
                         │   START     │
                         └──────┬──────┘
                                │
                                ▼
                         ┌─────────────┐
              ┌──────────│  SUPERVISOR │◄──────────┐
              │          └──────┬──────┘           │
              │                 │                  │
     ┌────────┴────────┬────────┴────────┬─────────┴────────┐
     │                 │                 │                  │
     ▼                 ▼                 ▼                  ▼
┌──────────┐    ┌──────────┐     ┌──────────┐       ┌──────────┐
│RESEARCHER│    │  CODER   │     │   RAG    │       │   MCP    │
└────┬─────┘    └────┬─────┘     └────┬─────┘       └────┬─────┘
     │               │                │                  │
     └───────────────┴────────────────┴──────────────────┘
                                │
                                ▼
                         ┌─────────────┐
                         │    END      │
                         └─────────────┘
```

## Agents

### 1. Supervisor Agent
- Routes tasks to appropriate specialist agents
- Determines when the task is complete
- Coordinates the workflow between agents

### 2. Researcher Agent
- Web search capabilities (using Tavily)
- Mathematical calculations
- Note-taking for cross-agent communication
- Time-sensitive queries

### 3. Coder Agent
- Code writing and generation
- Code analysis and debugging
- Python code execution (with stdout capture)
- File read/write operations

### 4. RAG Agent (NEW)
- Document indexing (PDF, TXT, Markdown)
- Knowledge base management with ChromaDB
- Semantic search and retrieval
- Question answering over documents

### 5. MCP Agent (NEW)
- Filesystem operations (read, write, list)
- External tool integrations
- MCP server connections
- Cross-system automation

## Setup

### 1. Install uv (if not installed)

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
source $HOME/.local/bin/env
```

### 2. Install Dependencies

```bash
cd langchain_proj
uv sync
```

### 3. Configure Environment Variables

Copy the example environment file and add your API keys:

```bash
cp .env.example .env
```

Edit `.env` with your API keys:
```
OPENAI_API_KEY=your-openai-api-key
TAVILY_API_KEY=your-tavily-api-key  # Optional, for web search
```

### 4. Run the System

**Interactive Mode:**
```bash
uv run python main.py
```

**Example Queries:**
```bash
uv run python main.py --examples
```

## Usage

### Basic Usage

```python
from graph import run_multi_agent

# Run a query
messages = run_multi_agent("Research Python best practices and write a hello world example")

# Print results
for msg in messages:
    print(f"[{msg.name or 'user'}]: {msg.content}")
```

### Custom LLM

```python
from langchain_openai import ChatOpenAI
from graph import build_multi_agent_graph

# Use a specific model
llm = ChatOpenAI(model="gpt-4o", temperature=0.7)
graph = build_multi_agent_graph(llm)

# Run with streaming
for event in graph.stream({"messages": [HumanMessage(content="Your query")]}):
    print(event)
```

### Adding New Agents

1. Create a new agent file in `agents/`:

```python
# agents/my_agent.py
from langgraph.prebuilt import create_react_agent

def create_my_agent(llm):
    tools = [...]  # Define your tools
    system_prompt = "..."
    return create_react_agent(model=llm, tools=tools, state_modifier=system_prompt)
```

2. Update `agents/__init__.py`

3. Add the agent to `graph.py`:
   - Import the agent creator
   - Add a node for the agent
   - Update supervisor routing
   - Add edges to/from supervisor

## Project Structure

```
langchain_proj/
├── agents/
│   ├── __init__.py      # Agent exports
│   ├── researcher.py    # Research agent with tools
│   ├── coder.py         # Coding agent with tools
│   ├── rag_agent.py     # RAG agent for document retrieval
│   ├── mcp_agent.py     # MCP agent for external integrations
│   └── supervisor.py    # Supervisor routing logic
├── rag.py               # RAG system (ChromaDB/FAISS)
├── mcp_client.py        # MCP client implementation
├── memory.py            # Memory utilities
├── graph.py             # LangGraph workflow
├── main.py              # Entry point
├── pyproject.toml       # Dependencies (uv)
├── .env.example         # Environment template
└── README.md            # Documentation
```

## Example Queries

**Research & Code:**
- "Research Python decorators and write a caching decorator"
- "What is LangGraph? Then show me a code example"

**RAG (Document Q&A):**
- "Index this PDF file: /path/to/document.pdf"
- "Search the knowledge base for information about machine learning"

**MCP (File Operations):**
- "List files in /tmp directory"
- "Write a Python script to a file"

**Multi-Agent Workflows:**
- "Research REST API best practices, write a Flask endpoint, and save it to a file"

## RAG Usage

```python
from rag import get_rag_system

# Get the RAG system
rag = get_rag_system()

# Add documents
rag.load_document("/path/to/file.pdf")

# Search
results = rag.retrieve("What is machine learning?", k=4)
```

## MCP Usage

```python
from mcp_client import MCP_TOOLS

# Available tools: mcp_filesystem_read, mcp_filesystem_write, mcp_filesystem_list
```

## Memory

The system uses LangGraph's `MemorySaver` for conversation persistence:

```python
# Same thread_id maintains conversation history
config = {"configurable": {"thread_id": "user_123"}}
result = graph.invoke(state, config)
```

## Extending the System

### Adding Tools

Add tools to agents by defining them with `@tool` decorator:

```python
from langchain_core.tools import tool

@tool
def my_custom_tool(param: str) -> str:
    """Description of what the tool does."""
    return result
```

### Customizing the Supervisor

Modify `agents/supervisor.py` to change routing logic or add new agent options.

## License

MIT
