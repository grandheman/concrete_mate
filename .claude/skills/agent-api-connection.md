# Skill: Connect Agents to AI Model APIs

Configure Python AI agents to use proprietary (OpenAI, Anthropic, Google) and open-source model APIs.

## When to Use
- User wants to connect an agent to OpenAI GPT models
- User wants to use Anthropic Claude in an agent
- User wants to use Google Gemini in an agent
- User needs a unified LLM client supporting multiple providers
- User asks about API keys, temperature, token limits, or model selection

## Instructions

### 1. Unified Multi-Provider LLM Client

```python
import os
from abc import ABC, abstractmethod
from dataclasses import dataclass


@dataclass
class LLMResponse:
    """Standardized response across all providers."""
    content: str
    model: str
    usage: dict  # {"prompt_tokens": int, "completion_tokens": int, "total_tokens": int}
    tool_calls: list[dict] | None = None
    stop_reason: str | None = None


class BaseLLMClient(ABC):
    """Abstract base for LLM provider clients."""

    @abstractmethod
    def chat(self, messages: list[dict], tools: list[dict] | None = None, **kwargs) -> LLMResponse:
        ...


class OpenAIClient(BaseLLMClient):
    """Client for OpenAI GPT models (GPT-4o, GPT-4o-mini, o1, o3)."""

    def __init__(self, model: str = "gpt-4o", api_key: str | None = None):
        from openai import OpenAI
        self.model = model
        self.client = OpenAI(api_key=api_key or os.environ["OPENAI_API_KEY"])

    def chat(self, messages, tools=None, temperature=0.7, max_tokens=4096, **kwargs) -> LLMResponse:
        params = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if tools:
            params["tools"] = tools
            params["tool_choice"] = kwargs.get("tool_choice", "auto")

        response = self.client.chat.completions.create(**params)
        choice = response.choices[0]

        tool_calls = None
        if choice.message.tool_calls:
            tool_calls = [
                {
                    "id": tc.id,
                    "name": tc.function.name,
                    "arguments": tc.function.arguments,
                }
                for tc in choice.message.tool_calls
            ]

        return LLMResponse(
            content=choice.message.content or "",
            model=response.model,
            usage={
                "prompt_tokens": response.usage.prompt_tokens,
                "completion_tokens": response.usage.completion_tokens,
                "total_tokens": response.usage.total_tokens,
            },
            tool_calls=tool_calls,
            stop_reason=choice.finish_reason,
        )


class AnthropicClient(BaseLLMClient):
    """Client for Anthropic Claude models (claude-sonnet-4-20250514, claude-opus-4-20250514)."""

    def __init__(self, model: str = "claude-sonnet-4-20250514", api_key: str | None = None):
        import anthropic
        self.model = model
        self.client = anthropic.Anthropic(api_key=api_key or os.environ["ANTHROPIC_API_KEY"])

    def chat(self, messages, tools=None, temperature=0.7, max_tokens=4096, **kwargs) -> LLMResponse:
        # Anthropic separates system from messages
        system_content = ""
        filtered_messages = []
        for m in messages:
            if m["role"] == "system":
                system_content = m["content"]
            else:
                filtered_messages.append(m)

        params = {
            "model": self.model,
            "messages": filtered_messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        if system_content:
            params["system"] = system_content
        if tools:
            params["tools"] = [
                {
                    "name": t["function"]["name"],
                    "description": t["function"]["description"],
                    "input_schema": t["function"]["parameters"],
                }
                for t in tools
            ]

        response = self.client.messages.create(**params)

        content = ""
        tool_calls = []
        for block in response.content:
            if block.type == "text":
                content += block.text
            elif block.type == "tool_use":
                tool_calls.append({
                    "id": block.id,
                    "name": block.name,
                    "arguments": json.dumps(block.input),
                })

        return LLMResponse(
            content=content,
            model=self.model,
            usage={
                "prompt_tokens": response.usage.input_tokens,
                "completion_tokens": response.usage.output_tokens,
                "total_tokens": response.usage.input_tokens + response.usage.output_tokens,
            },
            tool_calls=tool_calls if tool_calls else None,
            stop_reason=response.stop_reason,
        )


class GeminiClient(BaseLLMClient):
    """Client for Google Gemini models."""

    def __init__(self, model: str = "gemini-2.0-flash", api_key: str | None = None):
        import google.generativeai as genai
        self.model_name = model
        genai.configure(api_key=api_key or os.environ["GOOGLE_API_KEY"])
        self.model = genai.GenerativeModel(model)

    def chat(self, messages, tools=None, temperature=0.7, max_tokens=4096, **kwargs) -> LLMResponse:
        # Convert messages to Gemini format
        gemini_messages = []
        for m in messages:
            if m["role"] == "system":
                continue  # Handled via model config
            role = "user" if m["role"] == "user" else "model"
            gemini_messages.append({"role": role, "parts": [m["content"]]})

        generation_config = {
            "temperature": temperature,
            "max_output_tokens": max_tokens,
        }

        response = self.model.generate_content(
            gemini_messages,
            generation_config=generation_config,
        )

        return LLMResponse(
            content=response.text,
            model=self.model_name,
            usage={
                "prompt_tokens": response.usage_metadata.prompt_token_count,
                "completion_tokens": response.usage_metadata.candidates_token_count,
                "total_tokens": response.usage_metadata.total_token_count,
            },
        )
```

### 2. Provider Factory

```python
import json


def create_llm_client(provider: str, model: str | None = None, **kwargs) -> BaseLLMClient:
    """Factory to create the appropriate LLM client."""
    defaults = {
        "openai": ("gpt-4o", OpenAIClient),
        "anthropic": ("claude-sonnet-4-20250514", AnthropicClient),
        "google": ("gemini-2.0-flash", GeminiClient),
    }
    if provider not in defaults:
        raise ValueError(f"Unknown provider: {provider}. Choose from: {list(defaults.keys())}")

    default_model, client_class = defaults[provider]
    return client_class(model=model or default_model, **kwargs)


# Usage
client = create_llm_client("anthropic", model="claude-opus-4-20250514")
response = client.chat(
    messages=[
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "What is the capital of France?"},
    ]
)
print(response.content)
```

### 3. Secure API Key Management

```python
# .env file (NEVER commit this)
# OPENAI_API_KEY=sk-...
# ANTHROPIC_API_KEY=sk-ant-...
# GOOGLE_API_KEY=AI...

# config.py
import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent.parent / ".env")


def get_api_key(provider: str) -> str:
    key_map = {
        "openai": "OPENAI_API_KEY",
        "anthropic": "ANTHROPIC_API_KEY",
        "google": "GOOGLE_API_KEY",
        "huggingface": "HF_TOKEN",
    }
    env_var = key_map.get(provider)
    if not env_var:
        raise ValueError(f"Unknown provider: {provider}")
    value = os.environ.get(env_var)
    if not value:
        raise EnvironmentError(
            f"{env_var} not set. Add it to your .env file or export it."
        )
    return value
```

### 4. .gitignore for Security

```gitignore
.env
*.env
.env.*
!.env.example
```

### 5. Retry Logic with Exponential Backoff

```python
import time
import logging

logger = logging.getLogger(__name__)


def with_retry(fn, max_retries: int = 4, base_delay: float = 2.0):
    """Call fn with exponential backoff on failure."""
    for attempt in range(max_retries + 1):
        try:
            return fn()
        except Exception as e:
            if attempt == max_retries:
                raise
            delay = base_delay * (2 ** attempt)
            logger.warning(f"Attempt {attempt + 1} failed: {e}. Retrying in {delay}s...")
            time.sleep(delay)
```

### 6. Model Selection Guide

| Provider   | Model                  | Best For                            | Context Window | Cost Tier |
|-----------|------------------------|-------------------------------------|----------------|-----------|
| OpenAI    | gpt-4o                | General reasoning + vision          | 128K           | Medium    |
| OpenAI    | gpt-4o-mini           | Fast, cheap tasks                   | 128K           | Low       |
| OpenAI    | o3                    | Complex reasoning                   | 200K           | High      |
| Anthropic | claude-sonnet-4-20250514 | Balanced reasoning + coding      | 200K           | Medium    |
| Anthropic | claude-opus-4-20250514   | Best reasoning quality            | 200K           | High      |
| Anthropic | claude-haiku-4-5-20251001| Fast, cheap tasks                 | 200K           | Low       |
| Google    | gemini-2.0-flash      | Fast multimodal                     | 1M             | Low       |
| Google    | gemini-2.5-pro        | Complex reasoning                   | 1M             | Medium    |

### Best Practices

- **Never hardcode API keys**. Use `.env` files or secret managers.
- **Set temperature intentionally**: 0.0-0.3 for factual tasks, 0.5-0.7 for general use, 0.8-1.0 for creative tasks.
- **Respect rate limits**: Implement exponential backoff and track token usage.
- **Handle errors gracefully**: Catch provider-specific exceptions (e.g., `openai.RateLimitError`).
- **Log token usage**: Track costs by logging prompt/completion tokens per call.
- **Choose models by task**: Use cheaper, faster models for simple routing; reserve expensive models for complex reasoning.
