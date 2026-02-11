"""Coder agent with enhanced tools."""

from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
from langgraph.prebuilt import create_react_agent
import io
import sys


@tool
def python_repl(code: str) -> str:
    """
    Execute Python code and return the output.
    Use this to run Python code for calculations, data processing, or testing.
    
    Args:
        code: The Python code to execute
    
    Returns:
        The output of the code execution or error message
    """
    # Capture stdout
    old_stdout = sys.stdout
    sys.stdout = captured_output = io.StringIO()
    
    try:
        local_vars = {}
        exec(code, {"__builtins__": __builtins__}, local_vars)
        
        output = captured_output.getvalue()
        
        if not output and "result" in local_vars:
            output = str(local_vars["result"])
        elif not output and local_vars:
            last_var = list(local_vars.values())[-1]
            if not callable(last_var):
                output = str(last_var)
        
        return output if output else "Code executed successfully (no output)"
    except Exception as e:
        return f"Error executing code: {str(e)}"
    finally:
        sys.stdout = old_stdout


@tool
def analyze_code(code: str, language: str = "python") -> str:
    """
    Analyze code for potential issues and improvements.
    
    Args:
        code: The code to analyze
        language: The programming language (default: python)
    
    Returns:
        Analysis of the code including potential issues and suggestions
    """
    analysis = [f"📊 Code Analysis ({language}):"]
    analysis.append(f"  • Lines of code: {len(code.splitlines())}")
    analysis.append(f"  • Characters: {len(code)}")
    
    if language.lower() == "python":
        issues = []
        suggestions = []
        
        if "import *" in code:
            issues.append("Avoid 'import *' for better code clarity")
        if "except:" in code and "except Exception" not in code:
            issues.append("Bare 'except:' clauses should specify exception types")
        if "eval(" in code or "exec(" in code:
            issues.append("Use of eval/exec can be a security risk")
        if "print(" in code and "logging" not in code:
            suggestions.append("Consider using logging instead of print for production")
        if "def " in code and '"""' not in code:
            suggestions.append("Consider adding docstrings to functions")
        
        if issues:
            analysis.append("\n⚠️ Issues:")
            for issue in issues:
                analysis.append(f"  • {issue}")
        
        if suggestions:
            analysis.append("\n💡 Suggestions:")
            for s in suggestions:
                analysis.append(f"  • {s}")
        
        if not issues and not suggestions:
            analysis.append("\n✅ No major issues found!")
    
    return "\n".join(analysis)


@tool
def write_file(filepath: str, content: str) -> str:
    """
    Write content to a file. Use for saving code or data.
    
    Args:
        filepath: Path where to save the file
        content: Content to write to the file
    
    Returns:
        Confirmation or error message
    """
    import os
    try:
        base_dir = "/tmp/agent_workspace"
        os.makedirs(base_dir, exist_ok=True)
        
        full_path = os.path.join(base_dir, filepath)
        os.makedirs(os.path.dirname(full_path) if os.path.dirname(full_path) else base_dir, exist_ok=True)
        
        with open(full_path, "w") as f:
            f.write(content)
        
        return f"✅ File written: {full_path}"
    except Exception as e:
        return f"Error writing file: {str(e)}"


@tool
def read_file(filepath: str) -> str:
    """
    Read content from a file.
    
    Args:
        filepath: Path to the file to read
    
    Returns:
        File content or error message
    """
    import os
    try:
        base_dir = "/tmp/agent_workspace"
        full_path = os.path.join(base_dir, filepath)
        
        with open(full_path, "r") as f:
            return f.read()
    except FileNotFoundError:
        return f"File not found: {filepath}"
    except Exception as e:
        return f"Error reading file: {str(e)}"


def create_coder_agent(llm: ChatOpenAI = None):
    """
    Create a coder agent with coding tools.
    
    Args:
        llm: The language model to use
    
    Returns:
        A coder agent with coding tools
    """
    if llm is None:
        llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    
    tools = [python_repl, analyze_code, write_file, read_file]
    
    system_prompt = """You are an expert software developer with coding tools.

## Your Capabilities:
1. **Python REPL** - Execute Python code and see results
2. **Code Analysis** - Analyze code for issues and improvements  
3. **File Operations** - Read and write code files

## Guidelines:
- Always TEST code using python_repl before presenting
- Use analyze_code to check for issues
- Write clean, documented, efficient code
- Handle errors gracefully

## Tool Usage:
- Use `python_repl` to execute and test Python code
- Use `analyze_code` to review code quality
- Use `write_file` to save code to files
- Use `read_file` to access saved code

Always verify your code works by running it!"""

    # Create the agent using LangGraph's prebuilt function
    agent = create_react_agent(
        model=llm,
        tools=tools,
        prompt=system_prompt
    )
    
    return agent


def coder_node(state, agent):
    """
    Node function for the coder agent in the graph.
    
    Args:
        state: The current state of the conversation
        agent: The coder agent
    
    Returns:
        Updated state with the coder's response
    """
    result = agent.invoke(state)
    return {
        "messages": result["messages"],
        "sender": "coder"
    }
