# Skill: Build Conversational Agents with Microsoft AutoGen

Create multi-agent systems using Microsoft AutoGen where agents interact through structured conversations with code execution support.

## When to Use
- User wants to use Microsoft AutoGen for multi-agent systems
- User needs agents that can write and execute code safely
- User asks about conversational multi-agent patterns
- User wants containerized/isolated code execution
- User needs async, distributed agent communication

## Instructions

AutoGen models agent interactions as conversations. It supports sandboxed code execution, cross-language operations, and async messaging for scalable systems.

### 1. Installation

```bash
pip install autogen-agentchat autogen-ext[openai,docker] python-dotenv
```

### 2. Basic Two-Agent Conversation

```python
import os
from dotenv import load_dotenv

from autogen import ConversableAgent

load_dotenv()

# Configuration
llm_config = {
    "config_list": [
        {
            "model": "gpt-4o",
            "api_key": os.environ["OPENAI_API_KEY"],
        }
    ],
    "temperature": 0.3,
}

# Create agents
assistant = ConversableAgent(
    name="assistant",
    system_message=(
        "You are a helpful AI assistant. Solve tasks step by step. "
        "When you write Python code, put it in ```python blocks. "
        "Reply TERMINATE when the task is complete."
    ),
    llm_config=llm_config,
)

user_proxy = ConversableAgent(
    name="user_proxy",
    human_input_mode="NEVER",  # "ALWAYS", "TERMINATE", or "NEVER"
    max_consecutive_auto_reply=10,
    is_termination_msg=lambda msg: "TERMINATE" in msg.get("content", ""),
    code_execution_config={
        "work_dir": "coding_workspace",
        "use_docker": False,  # Set True for sandboxed execution
    },
)

# Start conversation
result = user_proxy.initiate_chat(
    assistant,
    message="Write a Python function to find the top 5 most common words in a text file.",
)
```

### 3. Group Chat with Multiple Agents

```python
from autogen import GroupChat, GroupChatManager

# Define specialized agents
planner = ConversableAgent(
    name="planner",
    system_message=(
        "You are a project planner. Break down complex tasks into clear, "
        "actionable steps. You do NOT write code — delegate coding to the coder."
    ),
    llm_config=llm_config,
)

coder = ConversableAgent(
    name="coder",
    system_message=(
        "You are an expert Python developer. Write clean, well-documented code "
        "based on the planner's specifications. Put code in ```python blocks."
    ),
    llm_config=llm_config,
)

reviewer = ConversableAgent(
    name="reviewer",
    system_message=(
        "You are a code reviewer. Review code for bugs, security issues, "
        "and adherence to best practices. Suggest improvements. "
        "Reply TERMINATE when the code is production-ready."
    ),
    llm_config=llm_config,
)

executor = ConversableAgent(
    name="executor",
    human_input_mode="NEVER",
    code_execution_config={"work_dir": "workspace", "use_docker": False},
    is_termination_msg=lambda msg: "TERMINATE" in msg.get("content", ""),
)

# Create group chat
group_chat = GroupChat(
    agents=[planner, coder, reviewer, executor],
    messages=[],
    max_round=20,
    speaker_selection_method="auto",  # LLM decides who speaks next
)

manager = GroupChatManager(groupchat=group_chat, llm_config=llm_config)

# Start the group conversation
result = executor.initiate_chat(
    manager,
    message="Build a REST API endpoint that converts CSV data to JSON format.",
)
```

### 4. Custom Speaker Selection

```python
def custom_speaker_selection(last_speaker, group_chat):
    """Define explicit turn-taking rules."""
    messages = group_chat.messages

    if last_speaker is planner:
        return coder
    elif last_speaker is coder:
        return reviewer
    elif last_speaker is reviewer:
        # If review passes, terminate; otherwise back to coder
        last_msg = messages[-1]["content"] if messages else ""
        if "LGTM" in last_msg or "approved" in last_msg.lower():
            return None  # End conversation
        return coder
    else:
        return planner


group_chat = GroupChat(
    agents=[planner, coder, reviewer, executor],
    messages=[],
    max_round=20,
    speaker_selection_method=custom_speaker_selection,
)
```

### 5. Registering Custom Functions

```python
from typing import Annotated


# Register a function that agents can call
@assistant.register_for_llm(description="Get stock price for a ticker symbol")
@user_proxy.register_for_execution()
def get_stock_price(
    ticker: Annotated[str, "Stock ticker symbol (e.g., AAPL)"]
) -> str:
    """Fetch current stock price."""
    # Replace with actual API call
    return f"${ticker}: $150.25 (+1.2%)"


@assistant.register_for_llm(description="Query a SQL database")
@user_proxy.register_for_execution()
def query_db(
    sql: Annotated[str, "SQL SELECT query to execute"]
) -> str:
    """Execute a read-only SQL query."""
    import sqlite3
    conn = sqlite3.connect("data.db")
    try:
        result = conn.execute(sql).fetchall()
        return str(result)
    except Exception as e:
        return f"Error: {e}"
    finally:
        conn.close()
```

### 6. Docker-Isolated Code Execution

```python
# Safe code execution in Docker containers
executor = ConversableAgent(
    name="executor",
    human_input_mode="NEVER",
    code_execution_config={
        "work_dir": "workspace",
        "use_docker": True,
        "docker_image": "python:3.12-slim",
        "timeout": 60,  # seconds
    },
)
```

### 7. Async Multi-Agent Communication

```python
import asyncio
from autogen import ConversableAgent


async def run_async_agents():
    assistant = ConversableAgent(
        name="assistant",
        system_message="You are a helpful assistant. Reply TERMINATE when done.",
        llm_config=llm_config,
    )

    user = ConversableAgent(
        name="user",
        human_input_mode="NEVER",
        is_termination_msg=lambda msg: "TERMINATE" in msg.get("content", ""),
    )

    result = await user.a_initiate_chat(
        assistant,
        message="Explain the observer design pattern in Python with a code example.",
    )
    return result


asyncio.run(run_async_agents())
```

### 8. Dependencies

```toml
[project]
dependencies = [
    "autogen-agentchat>=0.4",
    "autogen-ext[openai]>=0.4",
    "python-dotenv>=1.0",
]

[project.optional-dependencies]
docker = ["autogen-ext[docker]>=0.4"]
```

### Key Features

| Feature | Details |
|---------|---------|
| Conversation-based | Agents interact through structured message exchanges |
| Code execution | Built-in sandboxed Python execution (with optional Docker) |
| Group chat | Multiple agents with automatic or custom speaker selection |
| Function calling | Register Python functions as tools for agents |
| Human-in-the-loop | Configurable human input modes (ALWAYS, TERMINATE, NEVER) |
| Async support | Full async API for scalable, distributed systems |
| Termination | Flexible termination conditions via message content |

### Best Practices

- **Use Docker** for code execution in production to prevent security issues.
- **Set `max_consecutive_auto_reply`** to prevent infinite conversation loops.
- **Clear termination messages**: Ensure agents know to say "TERMINATE" when done.
- **Custom speaker selection**: Use explicit turn-taking for predictable workflows.
- **Separate concerns**: Give each agent a focused role — planners don't code, coders don't review.
- **`human_input_mode="TERMINATE"`**: Good default for interactive use — lets humans intervene when the conversation tries to end.
