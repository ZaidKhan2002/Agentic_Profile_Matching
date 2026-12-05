import os
from openai import OpenAI
import json

from file_assistant.fs_tool import read_file, list_files, write_file, search_in_file

_client = None


def _get_client():
    """Create the OpenRouter client on first use, not at import time."""
    global _client
    if _client is None:
        _client = OpenAI(
            base_url="https://openrouter.ai/api/v1",
            api_key=os.environ.get("OPENROUTER_API_KEY")
        )
    return _client

tools = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a resume file (PDF, TXT, or DOCX) and return its text content with metadata.",
            "parameters": {
                "type": "object",
                "properties": {
                    "filepath": {
                        "type": "string",
                        "description": "Path to the file to read"
                    }
                },
                "required": ["filepath"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "list_files",
            "description": "List all files in a directory, optionally filtered by file extension.",
            "parameters": {
                "type": "object",
                "properties": {
                    "directory": {
                        "type": "string",
                        "description": "Path to the directory to list files from"
                    },
                    "extension": {
                        "type": "string",
                        "description": "Optional file extension to filter by, e.g. '.pdf'"
                    }
                },
                "required": ["directory"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Write text content to a file, creating directories if needed.",
            "parameters": {
                "type": "object",
                "properties": {
                    "filepath": {
                        "type": "string",
                        "description": "Path to the file to write"
                    },
                    "content": {
                        "type": "string",
                        "description": "Text content to write to the file"
                    }
                },
                "required": ["filepath", "content"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "search_in_file",
            "description": "Search for a keyword inside a file's content and return matches with surrounding context.",
            "parameters": {
                "type": "object",
                "properties": {
                    "filepath": {
                        "type": "string",
                        "description": "Path to the file to search in"
                    },
                    "keyword": {
                        "type": "string",
                        "description": "Keyword to search for (case-insensitive)"
                    }
                },
                "required": ["filepath", "keyword"]
            }
        }
    }
]

def _read_file_tool(filepath):
    # the tool schema says "filepath"; fs_tool.read_file names its parameter text_file
    return read_file(filepath)


available_functions = {
    "read_file": _read_file_tool,
    "list_files": list_files,
    "write_file": write_file,
    "search_in_file": search_in_file
}

MODEL = "openrouter/free"
MAX_TOOL_ITERATIONS = 5


def _tool_error(message):
    print(f"[run_query] Tool error: {message}")
    return {"success": False, "error": message}


def _run_tool_call(tool_call):
    """Runs one tool call. Never raises: problems come back as {"success": False, "error": ...}
    so the model can see what went wrong and try again."""
    name = tool_call.function.name
    function_to_call = available_functions.get(name)
    if function_to_call is None:
        return _tool_error(f"unknown tool {str(name)[:50]!r}; available tools: {', '.join(available_functions)}")

    try:
        args = json.loads(tool_call.function.arguments or "{}")
    except (json.JSONDecodeError, TypeError) as e:
        detail = f"{e.msg} at line {e.lineno} column {e.colno}" if isinstance(e, json.JSONDecodeError) else str(e)
        return _tool_error(f"arguments for {name} are not valid JSON ({detail})")
    if not isinstance(args, dict):
        return _tool_error(f"arguments for {name} must be a JSON object, got {type(args).__name__}")

    try:
        return function_to_call(**args)
    except Exception as e:  # a tool bug or bad arguments must not end the conversation
        return _tool_error(f"{name} failed: {type(e).__name__}: {e}")


def run_query(user_query):
    messages = [{"role": "user", "content": user_query}]
    client = _get_client()

    # let the model call tools until it answers, for at most MAX_TOOL_ITERATIONS rounds
    for _ in range(MAX_TOOL_ITERATIONS):
        response = client.chat.completions.create(
            model=MODEL,
            messages=messages,
            tools=tools
        )
        message = response.choices[0].message

        if not message.tool_calls:
            print(message.content)
            return

        messages.append(message)
        for tool_call in message.tool_calls:
            result = _run_tool_call(tool_call)
            messages.append({
                "role": "tool",
                "tool_call_id": tool_call.id,
                "content": json.dumps(result, default=str)
            })

    # out of rounds: ask once more without tools so the model has to answer
    print(f"[run_query] Reached {MAX_TOOL_ITERATIONS} tool rounds, asking for a final answer without tools")
    final_response = client.chat.completions.create(
        model=MODEL,
        messages=messages
    )
    print(final_response.choices[0].message.content)


if __name__ == "__main__":
    run_query("List all files in the current directory")
