# Skill: Add Tools to an AI Agent

Integrate callable tools (functions, APIs, system commands) into a Python AI agent so the LLM can invoke them at runtime.

## When to Use
- User wants to give an agent the ability to call external functions
- User needs to add a web scraper, calculator, database query, or any callable tool
- User asks about function calling or tool use with LLMs
- User wants to extend agent capabilities beyond text generation

## Instructions

### 1. Tool Design Principles

Tools bridge the gap between what an LLM knows and what it can do. They provide:
- **Capability extensions**: Calculators, code execution, web scraping
- **Knowledge augmentation**: Database queries, search, file reads
- **System orchestration**: API calls, sending emails, managing infrastructure

Every tool needs:
1. A **Python callable** (the implementation)
2. A **JSON Schema** describing its name, purpose, and parameters
3. **Error handling** that returns structured error messages (not exceptions)

### 2. Tool Definition Pattern

```python
from typing import Any


def define_tool(fn, name: str, description: str, parameters: dict) -> dict:
    """Create a tool definition pairing a callable with its schema."""
    return {
        "function": fn,
        "schema": {
            "type": "function",
            "function": {
                "name": name,
                "description": description,
                "parameters": parameters,
            },
        },
    }
```

### 3. Example Tools

#### Web Search Tool
```python
import os

import requests


def web_search(query: str, num_results: int = 5) -> dict:
    """Search the web and return top results."""
    api_key = os.environ["SERP_API_KEY"]
    resp = requests.get(
        "https://serpapi.com/search",
        params={"q": query, "num": num_results, "api_key": api_key},
        timeout=10,
    )
    resp.raise_for_status()
    data = resp.json()
    results = [
        {"title": r["title"], "url": r["link"], "snippet": r.get("snippet", "")}
        for r in data.get("organic_results", [])[:num_results]
    ]
    return {"results": results}


WEB_SEARCH_TOOL = define_tool(
    fn=web_search,
    name="web_search",
    description="Search the web for current information. Use when the user asks about recent events or facts you're unsure about.",
    parameters={
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "The search query",
            },
            "num_results": {
                "type": "integer",
                "description": "Number of results to return (default 5)",
                "default": 5,
            },
        },
        "required": ["query"],
    },
)
```

#### File Read/Write Tool
```python
from pathlib import Path


def read_file(file_path: str) -> dict:
    """Read contents of a file."""
    path = Path(file_path)
    if not path.exists():
        return {"error": f"File not found: {file_path}"}
    if not path.is_file():
        return {"error": f"Not a file: {file_path}"}
    try:
        content = path.read_text(encoding="utf-8")
        return {"content": content, "size_bytes": path.stat().st_size}
    except Exception as e:
        return {"error": str(e)}


def write_file(file_path: str, content: str) -> dict:
    """Write content to a file, creating directories as needed."""
    path = Path(file_path)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        return {"status": "success", "path": str(path.resolve())}
    except Exception as e:
        return {"error": str(e)}


READ_FILE_TOOL = define_tool(
    fn=read_file,
    name="read_file",
    description="Read the contents of a file at the given path.",
    parameters={
        "type": "object",
        "properties": {
            "file_path": {"type": "string", "description": "Path to the file to read"}
        },
        "required": ["file_path"],
    },
)

WRITE_FILE_TOOL = define_tool(
    fn=write_file,
    name="write_file",
    description="Write content to a file. Creates parent directories if they don't exist.",
    parameters={
        "type": "object",
        "properties": {
            "file_path": {"type": "string", "description": "Path to write the file"},
            "content": {"type": "string", "description": "Content to write"},
        },
        "required": ["file_path", "content"],
    },
)
```

#### Python Code Execution Tool
```python
import io
import contextlib


def execute_python(code: str) -> dict:
    """Execute Python code in a sandboxed environment and capture output."""
    stdout_capture = io.StringIO()
    stderr_capture = io.StringIO()
    result = {"stdout": "", "stderr": "", "return_value": None}

    # Restricted builtins for safety
    safe_builtins = {
        "abs": abs, "all": all, "any": any, "bool": bool,
        "dict": dict, "enumerate": enumerate, "filter": filter,
        "float": float, "int": int, "len": len, "list": list,
        "map": map, "max": max, "min": min, "print": print,
        "range": range, "round": round, "set": set, "sorted": sorted,
        "str": str, "sum": sum, "tuple": tuple, "type": type,
        "zip": zip,
    }

    try:
        with contextlib.redirect_stdout(stdout_capture), \
             contextlib.redirect_stderr(stderr_capture):
            exec(code, {"__builtins__": safe_builtins})
        result["stdout"] = stdout_capture.getvalue()
        result["stderr"] = stderr_capture.getvalue()
    except Exception as e:
        result["stderr"] = f"{type(e).__name__}: {e}"

    return result


EXECUTE_PYTHON_TOOL = define_tool(
    fn=execute_python,
    name="execute_python",
    description="Execute Python code and return stdout/stderr output. Use for calculations, data processing, or testing logic.",
    parameters={
        "type": "object",
        "properties": {
            "code": {
                "type": "string",
                "description": "Python code to execute",
            }
        },
        "required": ["code"],
    },
)
```

#### Database Query Tool
```python
import sqlite3


def query_database(sql: str, db_path: str = "data.db") -> dict:
    """Execute a read-only SQL query and return results."""
    try:
        conn = sqlite3.connect(db_path)
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()
        # Safety: only allow SELECT statements
        if not sql.strip().upper().startswith("SELECT"):
            return {"error": "Only SELECT queries are allowed"}
        cursor.execute(sql)
        rows = [dict(row) for row in cursor.fetchall()]
        columns = [desc[0] for desc in cursor.description] if cursor.description else []
        conn.close()
        return {"columns": columns, "rows": rows, "row_count": len(rows)}
    except Exception as e:
        return {"error": str(e)}


QUERY_DB_TOOL = define_tool(
    fn=query_database,
    name="query_database",
    description="Execute a read-only SQL SELECT query against the SQLite database.",
    parameters={
        "type": "object",
        "properties": {
            "sql": {
                "type": "string",
                "description": "A SQL SELECT query to execute",
            },
            "db_path": {
                "type": "string",
                "description": "Path to the SQLite database file (default: data.db)",
                "default": "data.db",
            },
        },
        "required": ["sql"],
    },
)
```

### 4. Enhanced Tool Registry

```python
import json
import logging
from typing import Any, Callable

logger = logging.getLogger(__name__)


class ToolRegistry:
    """Registry that manages tool discovery, validation, and execution."""

    def __init__(self):
        self._tools: dict[str, Callable] = {}
        self._schemas: list[dict] = []

    def register(self, tool_def: dict):
        """Register a tool from a define_tool() definition."""
        name = tool_def["schema"]["function"]["name"]
        self._tools[name] = tool_def["function"]
        self._schemas.append(tool_def["schema"])
        logger.info(f"Registered tool: {name}")

    def register_many(self, *tool_defs: dict):
        for td in tool_defs:
            self.register(td)

    def get_schemas(self) -> list[dict] | None:
        return self._schemas if self._schemas else None

    def execute(self, name: str, arguments: dict) -> Any:
        if name not in self._tools:
            return {"error": f"Unknown tool: {name}"}
        try:
            logger.info(f"Executing tool: {name} with args: {arguments}")
            result = self._tools[name](**arguments)
            logger.info(f"Tool {name} returned successfully")
            return result
        except TypeError as e:
            return {"error": f"Invalid arguments for {name}: {e}"}
        except Exception as e:
            logger.exception(f"Tool {name} failed")
            return {"error": f"{type(e).__name__}: {e}"}

    def list_tools(self) -> list[str]:
        return list(self._tools.keys())
```

### 5. Registering Tools with the Agent

```python
from src.agent import Agent, AgentConfig

agent = Agent(config=AgentConfig(model="gpt-4o"))

# Register individual tools
agent.tool_registry.register(WEB_SEARCH_TOOL)
agent.tool_registry.register(READ_FILE_TOOL)

# Register multiple at once
agent.tool_registry.register_many(
    WRITE_FILE_TOOL,
    EXECUTE_PYTHON_TOOL,
    QUERY_DB_TOOL,
)
```

### 6. Best Practices

- **Clear descriptions**: Tool descriptions guide the LLM on when/how to use each tool. Be specific.
- **Constrained parameters**: Use JSON Schema `enum`, `minimum`, `maximum` to limit inputs.
- **Return structured data**: Always return dicts with consistent keys (e.g., `{"result": ...}` or `{"error": ...}`).
- **Security**: Restrict destructive operations. Use allowlists, validate inputs, sandbox code execution.
- **Idempotency**: Prefer tools that can be safely retried without side effects.
- **Composability**: Design tools that can be chained (output of one feeds into another).
