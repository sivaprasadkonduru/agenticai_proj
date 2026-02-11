"""Custom tools for agents."""

from langchain_core.tools import tool
from typing import Optional
import json
import datetime


# ============================================
# RESEARCH TOOLS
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
    
    # Safe evaluation with limited functions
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
    # In production, this would save to a database
    # For demo, we'll use a simple file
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


# ============================================
# CODING TOOLS
# ============================================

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
    import io
    import sys
    
    # Capture stdout
    old_stdout = sys.stdout
    sys.stdout = captured_output = io.StringIO()
    
    try:
        # Create a restricted execution environment
        local_vars = {}
        exec(code, {"__builtins__": __builtins__}, local_vars)
        
        # Get printed output
        output = captured_output.getvalue()
        
        # If no printed output, try to get a result
        if not output and "result" in local_vars:
            output = str(local_vars["result"])
        elif not output and local_vars:
            # Return the last assigned variable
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
    
    # Basic checks for Python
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
            suggestions.append("Consider using logging instead of print for production code")
        if "def " in code and '"""' not in code and "'''" not in code:
            suggestions.append("Consider adding docstrings to functions")
        
        if issues:
            analysis.append("\n⚠️ Issues found:")
            for issue in issues:
                analysis.append(f"  • {issue}")
        
        if suggestions:
            analysis.append("\n💡 Suggestions:")
            for suggestion in suggestions:
                analysis.append(f"  • {suggestion}")
        
        if not issues and not suggestions:
            analysis.append("\n✅ No major issues found!")
    
    return "\n".join(analysis)


@tool
def write_file(filepath: str, content: str) -> str:
    """
    Write content to a file. Use for saving code or data.
    
    Args:
        filepath: Path where to save the file (relative to workspace)
        content: Content to write to the file
    
    Returns:
        Confirmation or error message
    """
    try:
        # Ensure we're writing to a safe location
        import os
        base_dir = "/tmp/agent_workspace"
        os.makedirs(base_dir, exist_ok=True)
        
        full_path = os.path.join(base_dir, filepath)
        os.makedirs(os.path.dirname(full_path), exist_ok=True)
        
        with open(full_path, "w") as f:
            f.write(content)
        
        return f"File written successfully: {full_path}"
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
    try:
        import os
        base_dir = "/tmp/agent_workspace"
        full_path = os.path.join(base_dir, filepath)
        
        with open(full_path, "r") as f:
            return f.read()
    except FileNotFoundError:
        return f"File not found: {filepath}"
    except Exception as e:
        return f"Error reading file: {str(e)}"


# Tool collections for different agents
RESEARCH_TOOLS = [get_current_time, calculate, save_note, retrieve_note]
CODING_TOOLS = [python_repl, analyze_code, write_file, read_file]
ALL_TOOLS = RESEARCH_TOOLS + CODING_TOOLS
