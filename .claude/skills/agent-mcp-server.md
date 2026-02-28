# Skill: Build a Model Context Protocol (MCP) Server

Create an MCP server in Python that exposes tools, resources, and prompts to any MCP-compatible AI client.

## When to Use
- User wants to create an MCP server for tool interoperability
- User needs to expose Python functions as MCP tools
- User asks about Model Context Protocol or standardized agent-tool interfaces
- User wants plug-and-play tool servers that work with Claude Desktop, VS Code, or other MCP clients

## Instructions

The Model Context Protocol (MCP), created by Anthropic, provides a standardized way to expose tools, resources, and prompts to AI models. It enables plug-and-play interoperability — like an "HDMI cable" for AI tools.

### 1. Installation

```bash
pip install mcp python-dotenv
```

### 2. Basic MCP Server

```python
from mcp.server.fastmcp import FastMCP

# Create server
mcp = FastMCP("my-agent-tools")


# Define tools
@mcp.tool()
def calculator(expression: str) -> str:
    """Evaluate a mathematical expression and return the result.

    Args:
        expression: A valid Python math expression (e.g., '2 ** 10 + 3')
    """
    try:
        result = eval(expression, {"__builtins__": {}}, {})
        return str(result)
    except Exception as e:
        return f"Error: {e}"


@mcp.tool()
def word_count(text: str) -> str:
    """Count the number of words in a text.

    Args:
        text: The text to count words in
    """
    count = len(text.split())
    return f"Word count: {count}"


@mcp.tool()
def search_files(pattern: str, directory: str = ".") -> str:
    """Search for files matching a glob pattern.

    Args:
        pattern: Glob pattern to match (e.g., '*.py', '**/*.md')
        directory: Directory to search in (default: current directory)
    """
    from pathlib import Path
    matches = list(Path(directory).glob(pattern))
    if not matches:
        return f"No files matching '{pattern}' in {directory}"
    return "\n".join(str(m) for m in matches[:50])


# Run the server
if __name__ == "__main__":
    mcp.run()
```

### 3. MCP Resources (Read-Only Data Sources)

```python
@mcp.resource("config://app")
def get_app_config() -> str:
    """Provide the application configuration."""
    import json
    config = {
        "app_name": "My Agent",
        "version": "1.0.0",
        "environment": "development",
    }
    return json.dumps(config, indent=2)


@mcp.resource("db://schema")
def get_database_schema() -> str:
    """Provide the database schema for context."""
    return (
        "Tables:\n"
        "- users (id, name, email, created_at)\n"
        "- orders (id, user_id, product_id, quantity, total, status)\n"
        "- products (id, name, price, stock, category)\n"
    )


@mcp.resource("file://{path}")
def read_file(path: str) -> str:
    """Read a file and return its contents.

    Args:
        path: Path to the file to read
    """
    from pathlib import Path
    file_path = Path(path)
    if not file_path.exists():
        return f"File not found: {path}"
    return file_path.read_text(encoding="utf-8")
```

### 4. MCP Prompts (Reusable Prompt Templates)

```python
@mcp.prompt()
def code_review(code: str, language: str = "python") -> str:
    """Generate a code review prompt.

    Args:
        code: The code to review
        language: Programming language (default: python)
    """
    return f"""Please review this {language} code:

```{language}
{code}
```

Evaluate:
1. Code quality and readability
2. Potential bugs or edge cases
3. Performance considerations
4. Security vulnerabilities
5. Suggestions for improvement"""


@mcp.prompt()
def debug_error(error_message: str, code_context: str = "") -> str:
    """Generate a debugging prompt.

    Args:
        error_message: The error message to debug
        code_context: Optional surrounding code for context
    """
    prompt = f"Debug this error:\n\n```\n{error_message}\n```"
    if code_context:
        prompt += f"\n\nRelevant code:\n```python\n{code_context}\n```"
    prompt += "\n\nProvide: root cause, fix, and prevention strategy."
    return prompt
```

### 5. Database-Connected MCP Server

```python
import sqlite3
import json

mcp = FastMCP("database-tools")


def get_db():
    conn = sqlite3.connect("app.db")
    conn.row_factory = sqlite3.Row
    return conn


@mcp.tool()
def query_database(sql: str) -> str:
    """Execute a read-only SQL query against the application database.

    Args:
        sql: A SQL SELECT query to execute. Only SELECT queries are allowed.
    """
    if not sql.strip().upper().startswith("SELECT"):
        return "Error: Only SELECT queries are allowed"
    try:
        conn = get_db()
        rows = conn.execute(sql).fetchall()
        result = [dict(row) for row in rows]
        conn.close()
        return json.dumps(result, indent=2, default=str)
    except sqlite3.Error as e:
        return f"SQL Error: {e}"


@mcp.tool()
def list_tables() -> str:
    """List all tables in the database."""
    conn = get_db()
    tables = conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table'"
    ).fetchall()
    conn.close()
    return "\n".join(t["name"] for t in tables)


@mcp.tool()
def describe_table(table_name: str) -> str:
    """Get the schema of a specific table.

    Args:
        table_name: Name of the table to describe
    """
    conn = get_db()
    try:
        cols = conn.execute(f"PRAGMA table_info({table_name})").fetchall()
        conn.close()
        if not cols:
            return f"Table '{table_name}' not found"
        lines = [f"  {c['name']} ({c['type']}){' NOT NULL' if c['notnull'] else ''}" for c in cols]
        return f"Table: {table_name}\n" + "\n".join(lines)
    except sqlite3.Error as e:
        return f"Error: {e}"
```

### 6. MCP Client Configuration

To use your MCP server with Claude Desktop or other clients, add it to the configuration:

```json
{
  "mcpServers": {
    "my-agent-tools": {
      "command": "python",
      "args": ["/path/to/server.py"],
      "env": {
        "DATABASE_URL": "sqlite:///app.db"
      }
    }
  }
}
```

For Claude Code, add to `.claude/settings.json`:
```json
{
  "mcpServers": {
    "my-agent-tools": {
      "command": "python",
      "args": ["server.py"]
    }
  }
}
```

### 7. Running and Testing

```bash
# Run the server directly (stdio transport)
python server.py

# Run with SSE transport for web clients
python -c "
from server import mcp
mcp.run(transport='sse')
"

# Test with MCP Inspector
npx @modelcontextprotocol/inspector python server.py
```

### 8. Dependencies

```toml
[project]
dependencies = [
    "mcp>=1.0",
    "python-dotenv>=1.0",
]
```

### Key Concepts

- **Tools**: Functions the AI can invoke to perform actions (calculations, API calls, file operations).
- **Resources**: Read-only data sources the AI can reference for context (configs, schemas, documentation).
- **Prompts**: Reusable prompt templates for common tasks (code review, debugging, analysis).
- **Transports**: stdio (for local CLI tools) or SSE (for web-based clients).

### Best Practices

- **Clear docstrings**: MCP uses function docstrings as tool descriptions — make them precise.
- **Type annotations**: Use Python type hints — MCP auto-generates JSON schemas from them.
- **Read-only defaults**: Default to read-only database access; require explicit permission for writes.
- **Error returns**: Return error strings rather than raising exceptions — the AI can adapt.
- **Resource URIs**: Use meaningful URI schemes (`config://`, `db://`, `file://`) for discoverability.
- **Security**: Validate all inputs, especially file paths and SQL queries, to prevent injection.
