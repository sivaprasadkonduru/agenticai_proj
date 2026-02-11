"""Main entry point for the multi-agent system."""

import os
import uuid
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage

from graph import build_multi_agent_graph, run_multi_agent

# Load environment variables
load_dotenv()


def main():
    """Run the multi-agent system interactively with memory."""
    print("=" * 60)
    print("🤖 Multi-Agent System with LangGraph & LangChain")
    print("=" * 60)
    print("\nThis system uses a supervisor to coordinate between:")
    print("  📚 Researcher - Web search, calculations, note-taking")
    print("  💻 Coder - Code writing, execution, and analysis")
    print("  📄 RAG - Document indexing and knowledge retrieval")
    print("  🔌 MCP - Filesystem and external tool integrations")
    print("\n📝 Memory is ENABLED - I remember our conversation!")
    print("\nCommands:")
    print("  'quit' or 'exit' - End the session")
    print("  'new' - Start a new conversation (clear memory)")
    print("=" * 60)
    
    # Initialize the LLM
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    
    # Build the graph with memory enabled
    graph = build_multi_agent_graph(llm, enable_memory=True)
    
    # Generate a unique thread ID for this session
    thread_id = str(uuid.uuid4())
    config = {"configurable": {"thread_id": thread_id}}
    print(f"\n🔑 Session ID: {thread_id[:8]}...")
    
    while True:
        print("\n")
        user_input = input("You: ").strip()
        
        if not user_input:
            continue
        
        if user_input.lower() in ["quit", "exit", "q"]:
            print("\nGoodbye! 👋")
            break
        
        if user_input.lower() == "new":
            thread_id = str(uuid.uuid4())
            config = {"configurable": {"thread_id": thread_id}}
            print(f"\n🔄 New conversation started! Session ID: {thread_id[:8]}...")
            continue
        
        try:
            # Run the multi-agent workflow with memory
            initial_state = {
                "messages": [HumanMessage(content=user_input)],
                "next": "",
                "sender": "user"
            }
            
            print("\n🔄 Processing your request...\n")
            
            # Stream the execution for visibility
            for event in graph.stream(initial_state, config):
                for node_name, node_output in event.items():
                    if node_name != "__end__":
                        print(f"--- {node_name.upper()} ---")
                        if "messages" in node_output and node_output["messages"]:
                            last_msg = node_output["messages"][-1]
                            if hasattr(last_msg, 'content'):
                                # Show more content
                                content = last_msg.content
                                if len(content) > 800:
                                    print(f"{content[:800]}...")
                                else:
                                    print(content)
                        if "next" in node_output:
                            print(f"➡️ Next: {node_output['next']}")
                        print()
            
            print("=" * 60)
            
        except Exception as e:
            print(f"\n❌ Error: {str(e)}")
            print("Please check your API keys and try again.")


def example_queries():
    """Run some example queries to demonstrate the system."""
    print("Running example queries...\n")
    
    examples = [
        "Research the latest trends in AI agents and then write a Python function to create a simple chatbot.",
        "What is LangGraph? Explain it and show me a code example.",
        "Write a Python function to calculate fibonacci numbers efficiently."
    ]
    
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    
    for i, query in enumerate(examples, 1):
        print(f"\n{'='*60}")
        print(f"Example {i}: {query}")
        print("=" * 60)
        
        messages = run_multi_agent(query, llm)
        
        print("\nFinal Response:")
        for msg in messages:
            if hasattr(msg, 'name'):
                print(f"\n[{msg.name or 'user'}]: {msg.content[:300]}...")
            else:
                print(f"\n[message]: {msg.content[:300]}...")


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1 and sys.argv[1] == "--examples":
        example_queries()
    else:
        main()
