"""
Example tools that can be registered with the State Manager.

Tools are functions that the LLM can request to execute.
They receive arguments as a dict and return a result.
"""

import asyncio
from datetime import datetime
from typing import Any
import math


# =============================================================================
# Synchronous Tools
# =============================================================================

def calculator(args: dict[str, Any]) -> str:
    """
    A simple calculator tool.
    
    Args:
        args: {"expression": "2 + 2"} or {"operation": "add", "a": 2, "b": 2}
    """
    if "expression" in args:
        # Evaluate simple expression (be careful with eval in production!)
        try:
            # Only allow safe operations
            allowed = set("0123456789+-*/.() ")
            expr = args["expression"]
            if all(c in allowed for c in expr):
                result = eval(expr)
                return f"Result: {result}"
            else:
                return "Error: Invalid characters in expression"
        except Exception as e:
            return f"Error: {e}"
    
    operation = args.get("operation", "add")
    a = float(args.get("a", 0))
    b = float(args.get("b", 0))
    
    operations = {
        "add": a + b,
        "subtract": a - b,
        "multiply": a * b,
        "divide": a / b if b != 0 else "Error: Division by zero",
        "power": a ** b,
        "sqrt": math.sqrt(a),
    }
    
    result = operations.get(operation, "Unknown operation")
    return f"Result: {result}"


def get_current_time(args: dict[str, Any]) -> str:
    """Get the current date and time."""
    format_str = args.get("format", "%Y-%m-%d %H:%M:%S")
    return datetime.now().strftime(format_str)


def word_count(args: dict[str, Any]) -> str:
    """Count words in a text."""
    text = args.get("text", "")
    words = len(text.split())
    chars = len(text)
    return f"Words: {words}, Characters: {chars}"


# =============================================================================
# Async Tools
# =============================================================================

async def web_search(args: dict[str, Any]) -> str:
    """
    Simulated web search (replace with real implementation).
    
    In production, this would call an actual search API.
    """
    query = args.get("query", "")
    
    # Simulate network delay
    await asyncio.sleep(0.5)
    
    # Simulated results
    return f"Search results for '{query}':\n" \
           f"1. Example result about {query}\n" \
           f"2. Another relevant page about {query}\n" \
           f"3. More information on {query}"


async def fetch_weather(args: dict[str, Any]) -> str:
    """
    Simulated weather lookup (replace with real API).
    """
    location = args.get("location", "Unknown")
    
    # Simulate API call
    await asyncio.sleep(0.3)
    
    # Simulated response
    return f"Weather in {location}: Sunny, 22°C, Humidity: 45%"


# =============================================================================
# Tool Definitions (JSON Schema format)
# =============================================================================

TOOL_DEFINITIONS = {
    "calculator": {
        "name": "calculator",
        "description": "Perform mathematical calculations",
        "parameters": {
            "type": "object",
            "properties": {
                "expression": {
                    "type": "string",
                    "description": "A mathematical expression like '2 + 2'"
                },
                "operation": {
                    "type": "string",
                    "enum": ["add", "subtract", "multiply", "divide", "power", "sqrt"],
                    "description": "The operation to perform"
                },
                "a": {
                    "type": "number",
                    "description": "First operand"
                },
                "b": {
                    "type": "number",
                    "description": "Second operand (not needed for sqrt)"
                }
            }
        }
    },
    "get_current_time": {
        "name": "get_current_time",
        "description": "Get the current date and time",
        "parameters": {
            "type": "object",
            "properties": {
                "format": {
                    "type": "string",
                    "description": "Optional strftime format string"
                }
            }
        }
    },
    "word_count": {
        "name": "word_count",
        "description": "Count words and characters in text",
        "parameters": {
            "type": "object",
            "properties": {
                "text": {
                    "type": "string",
                    "description": "The text to analyze"
                }
            },
            "required": ["text"]
        }
    },
    "web_search": {
        "name": "web_search",
        "description": "Search the web for information",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "The search query"
                }
            },
            "required": ["query"]
        }
    },
    "fetch_weather": {
        "name": "fetch_weather",
        "description": "Get current weather for a location",
        "parameters": {
            "type": "object",
            "properties": {
                "location": {
                    "type": "string",
                    "description": "City or location name"
                }
            },
            "required": ["location"]
        }
    }
}


def register_all_tools(state_manager) -> None:
    """
    Helper to register all example tools with a state manager.
    
    Usage:
        from tools import register_all_tools
        register_all_tools(state_manager)
    """
    tools = {
        "calculator": calculator,
        "get_current_time": get_current_time,
        "word_count": word_count,
        "web_search": web_search,
        "fetch_weather": fetch_weather,
    }
    
    for name, func in tools.items():
        definition = TOOL_DEFINITIONS[name]
        state_manager.register_tool(
            name=name,
            function=func,
            description=definition["description"],
            parameters=definition["parameters"],
        )
