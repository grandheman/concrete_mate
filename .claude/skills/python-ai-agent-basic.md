# Skill: Create a Basic Python AI Agent

Build a foundational AI agent in Python with dynamic control flow, tool use, and an observe-plan-act loop.

## When to Use
- User wants to create an AI agent from scratch in Python
- User needs a basic agent scaffold with an LLM reasoning loop
- User asks for an agent that can plan, act, and observe

## Instructions

Create a Python AI agent with the following architecture:

### 1. Project Structure
```
agent_project/
├── pyproject.toml
├── .env
├── src/
│   ├── __init__.py
│   ├── agent.py          # Core agent loop
│   ├── config.py         # Configuration and env vars
│   ├── llm_client.py     # LLM API client
│   ├── system_prompt.py  # Agent identity/persona
│   └── tools/
│       ├── __init__.py
│       └── base.py       # Base tool interface
├── tests/
│   ├── __init__.py
│   └── test_agent.py
└── main.py
```

### 2. Core Agent Implementation (`agent.py`)

```python
import json
from dataclasses import dataclass, field
from typing import Any

from .llm_client import LLMClient
from .system_prompt import SYSTEM_PROMPT
from .tools.base import ToolRegistry


@dataclass
class Message:
    role: str  # "system", "user", "assistant", "tool"
    content: str
    tool_call_id: str | None = None
    tool_calls: list[dict] | None = None


@dataclass
class AgentConfig:
    model: str = "gpt-4o"
    temperature: float = 0.7
    max_tokens: int = 4096
    max_iterations: int = 10


class Agent:
    """An AI agent with an observe-plan-act loop and tool use capability."""

    def __init__(self, config: AgentConfig | None = None):
        self.config = config or AgentConfig()
        self.llm = LLMClient(model=self.config.model)
        self.tool_registry = ToolRegistry()
        self.conversation_history: list[Message] = [
            Message(role="system", content=SYSTEM_PROMPT)
        ]

    def register_tool(self, tool_fn, name: str, description: str, parameters: dict):
        """Register a callable tool the agent can invoke."""
        self.tool_registry.register(tool_fn, name, description, parameters)

    def run(self, user_input: str) -> str:
        """Execute the agent's observe-plan-act loop."""
        self.conversation_history.append(
            Message(role="user", content=user_input)
        )

        for iteration in range(self.config.max_iterations):
            response = self.llm.chat_completion(
                messages=[
                    {"role": m.role, "content": m.content}
                    for m in self.conversation_history
                ],
                tools=self.tool_registry.get_tool_schemas(),
                temperature=self.config.temperature,
                max_tokens=self.config.max_tokens,
            )

            assistant_message = response.choices[0].message

            # If no tool calls, the agent has its final answer
            if not assistant_message.tool_calls:
                final_reply = assistant_message.content
                self.conversation_history.append(
                    Message(role="assistant", content=final_reply)
                )
                return final_reply

            # Process tool calls
            self.conversation_history.append(
                Message(
                    role="assistant",
                    content=assistant_message.content or "",
                    tool_calls=[
                        {
                            "id": tc.id,
                            "type": "function",
                            "function": {
                                "name": tc.function.name,
                                "arguments": tc.function.arguments,
                            },
                        }
                        for tc in assistant_message.tool_calls
                    ],
                )
            )

            for tool_call in assistant_message.tool_calls:
                fn_name = tool_call.function.name
                fn_args = json.loads(tool_call.function.arguments)

                result = self.tool_registry.execute(fn_name, fn_args)

                self.conversation_history.append(
                    Message(
                        role="tool",
                        content=json.dumps(result),
                        tool_call_id=tool_call.id,
                    )
                )

        return "Agent reached maximum iterations without a final answer."
```

### 3. LLM Client (`llm_client.py`)

```python
import os

from openai import OpenAI


class LLMClient:
    """Thin wrapper around the OpenAI-compatible chat completions API."""

    def __init__(self, model: str = "gpt-4o"):
        self.client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
        self.model = model

    def chat_completion(self, messages, tools=None, temperature=0.7, max_tokens=4096):
        kwargs = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"
        return self.client.chat.completions.create(**kwargs)
```

### 4. Tool Registry (`tools/base.py`)

```python
from typing import Any, Callable


class ToolRegistry:
    """Registry for agent-callable tools."""

    def __init__(self):
        self._tools: dict[str, Callable] = {}
        self._schemas: list[dict] = []

    def register(
        self,
        fn: Callable,
        name: str,
        description: str,
        parameters: dict,
    ):
        self._tools[name] = fn
        self._schemas.append(
            {
                "type": "function",
                "function": {
                    "name": name,
                    "description": description,
                    "parameters": parameters,
                },
            }
        )

    def get_tool_schemas(self) -> list[dict]:
        return self._schemas if self._schemas else None

    def execute(self, name: str, arguments: dict) -> Any:
        if name not in self._tools:
            return {"error": f"Unknown tool: {name}"}
        try:
            return self._tools[name](**arguments)
        except Exception as e:
            return {"error": str(e)}
```

### 5. System Prompt (`system_prompt.py`)

```python
SYSTEM_PROMPT = """You are a helpful AI assistant with access to tools.

Your approach to tasks:
1. OBSERVE: Understand what the user is asking.
2. PLAN: Break complex tasks into sub-steps.
3. ACT: Use your available tools to accomplish each step.
4. REFLECT: Evaluate the results and decide next steps.

Guidelines:
- Always explain your reasoning before using a tool.
- If a tool returns an error, try an alternative approach.
- Provide clear, concise final answers.
- Never fabricate information; use tools to verify facts.
"""
```

### 6. Configuration (`config.py`)

```python
import os
from pathlib import Path

from dotenv import load_dotenv

# Load .env from project root
load_dotenv(Path(__file__).resolve().parent.parent / ".env")


def get_api_key(provider: str = "openai") -> str:
    key_map = {
        "openai": "OPENAI_API_KEY",
        "anthropic": "ANTHROPIC_API_KEY",
        "google": "GOOGLE_API_KEY",
    }
    env_var = key_map.get(provider)
    if not env_var:
        raise ValueError(f"Unknown provider: {provider}")
    value = os.environ.get(env_var)
    if not value:
        raise EnvironmentError(f"{env_var} not set in environment or .env file")
    return value
```

### 7. Entry Point (`main.py`)

```python
from src.agent import Agent, AgentConfig


def calculator(expression: str) -> dict:
    """Safely evaluate a math expression."""
    try:
        result = eval(expression, {"__builtins__": {}}, {})
        return {"result": result}
    except Exception as e:
        return {"error": str(e)}


def main():
    agent = Agent(config=AgentConfig(model="gpt-4o", temperature=0.3))

    agent.register_tool(
        tool_fn=calculator,
        name="calculator",
        description="Evaluate a mathematical expression and return the result.",
        parameters={
            "type": "object",
            "properties": {
                "expression": {
                    "type": "string",
                    "description": "A valid Python math expression, e.g. '2 ** 10 + 3'",
                }
            },
            "required": ["expression"],
        },
    )

    print("Agent ready. Type 'quit' to exit.\n")
    while True:
        user_input = input("You: ")
        if user_input.strip().lower() == "quit":
            break
        response = agent.run(user_input)
        print(f"\nAgent: {response}\n")


if __name__ == "__main__":
    main()
```

### 8. pyproject.toml

```toml
[project]
name = "python-ai-agent"
version = "0.1.0"
requires-python = ">=3.11"
dependencies = [
    "openai>=1.0",
    "python-dotenv>=1.0",
]

[project.optional-dependencies]
dev = ["pytest>=8.0", "pytest-asyncio>=0.23"]
```

### 9. .env Template

```env
OPENAI_API_KEY=sk-your-key-here
```

## Key Design Principles

- **Dynamic control flow**: The LLM decides at runtime whether to call tools or return a final answer.
- **Observe-Plan-Act loop**: The agent iterates with tool feedback until it converges on an answer.
- **Stateless LLM, stateful agent**: Conversation history is maintained by the agent, not the model.
- **Max iteration guard**: Prevents infinite loops with a configurable cap.
- **Clean separation**: LLM client, tools, and agent logic are decoupled for testability.

## Adapting for Different LLM Providers

- **Anthropic Claude**: Replace `LLMClient` with the `anthropic` SDK; use `client.messages.create()` with `tools` parameter.
- **Google Gemini**: Use `google-generativeai` SDK; adapt tool calling to Gemini's function-calling format.
- **Local models**: Use `transformers` pipeline or an OpenAI-compatible local server (e.g., vLLM, Ollama).
