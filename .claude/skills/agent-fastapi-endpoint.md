# Skill: Serve an AI Agent via FastAPI

Create a production-ready FastAPI application that exposes an AI agent as a REST API with streaming support.

## When to Use
- User wants to deploy an agent as a web API
- User needs a REST endpoint to interact with an agent
- User asks about serving agents with FastAPI
- User needs streaming responses from an agent
- User wants to build a chat API backend

## Instructions

### 1. Project Structure

```
agent_api/
├── pyproject.toml
├── .env
├── app/
│   ├── __init__.py
│   ├── main.py           # FastAPI application
│   ├── routes/
│   │   ├── __init__.py
│   │   ├── chat.py        # Chat endpoints
│   │   └── health.py      # Health check
│   ├── models/
│   │   ├── __init__.py
│   │   └── schemas.py     # Pydantic request/response models
│   ├── agent/
│   │   ├── __init__.py
│   │   ├── core.py        # Agent implementation
│   │   └── tools.py       # Agent tools
│   └── config.py          # Settings
└── tests/
    └── test_api.py
```

### 2. Pydantic Schemas (`models/schemas.py`)

```python
from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=10000, description="User message")
    session_id: str | None = Field(None, description="Session ID for conversation continuity")
    model: str = Field("gpt-4o", description="Model to use")
    temperature: float = Field(0.7, ge=0.0, le=2.0, description="Sampling temperature")


class ToolCallInfo(BaseModel):
    name: str
    arguments: dict
    result: str


class ChatResponse(BaseModel):
    response: str
    session_id: str
    model: str
    tool_calls: list[ToolCallInfo] = []
    usage: dict = {}


class HealthResponse(BaseModel):
    status: str
    version: str
```

### 3. Configuration (`config.py`)

```python
import os
from functools import lru_cache

from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    app_name: str = "AI Agent API"
    version: str = "0.1.0"
    openai_api_key: str = ""
    anthropic_api_key: str = ""
    default_model: str = "gpt-4o"
    max_sessions: int = 1000
    cors_origins: list[str] = ["*"]

    model_config = {"env_file": ".env"}


@lru_cache
def get_settings() -> Settings:
    return Settings()
```

### 4. FastAPI Application (`main.py`)

```python
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from .config import get_settings
from .routes import chat, health


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup and shutdown logic."""
    settings = get_settings()
    print(f"Starting {settings.app_name} v{settings.version}")
    yield
    print("Shutting down...")


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(
        title=settings.app_name,
        version=settings.version,
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(health.router, tags=["health"])
    app.include_router(chat.router, prefix="/api/v1", tags=["chat"])

    return app


app = create_app()
```

### 5. Chat Routes (`routes/chat.py`)

```python
import uuid

from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse

from ..agent.core import AgentManager
from ..models.schemas import ChatRequest, ChatResponse

router = APIRouter()
agent_manager = AgentManager()


@router.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """Send a message to the agent and get a response."""
    session_id = request.session_id or str(uuid.uuid4())

    try:
        result = await agent_manager.handle_message(
            session_id=session_id,
            message=request.message,
            model=request.model,
            temperature=request.temperature,
        )
        return ChatResponse(
            response=result["content"],
            session_id=session_id,
            model=request.model,
            tool_calls=result.get("tool_calls", []),
            usage=result.get("usage", {}),
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/chat/stream")
async def chat_stream(request: ChatRequest):
    """Stream a response from the agent using Server-Sent Events."""
    session_id = request.session_id or str(uuid.uuid4())

    async def event_generator():
        async for chunk in agent_manager.handle_message_stream(
            session_id=session_id,
            message=request.message,
            model=request.model,
            temperature=request.temperature,
        ):
            yield f"data: {chunk}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "Connection": "keep-alive"},
    )


@router.delete("/sessions/{session_id}")
async def clear_session(session_id: str):
    """Clear a conversation session."""
    agent_manager.clear_session(session_id)
    return {"status": "cleared", "session_id": session_id}
```

### 6. Health Check (`routes/health.py`)

```python
from fastapi import APIRouter

from ..config import get_settings
from ..models.schemas import HealthResponse

router = APIRouter()


@router.get("/health", response_model=HealthResponse)
async def health_check():
    settings = get_settings()
    return HealthResponse(status="healthy", version=settings.version)
```

### 7. Agent Manager (`agent/core.py`)

```python
import json
import uuid
from collections import defaultdict

from openai import AsyncOpenAI

from ..config import get_settings


class AgentManager:
    """Manages agent sessions and message handling."""

    SYSTEM_PROMPT = (
        "You are a helpful AI assistant. Be concise and accurate. "
        "Use your tools when appropriate."
    )

    def __init__(self):
        settings = get_settings()
        self.client = AsyncOpenAI(api_key=settings.openai_api_key)
        self.sessions: dict[str, list[dict]] = defaultdict(list)

    async def handle_message(
        self, session_id: str, message: str, model: str, temperature: float
    ) -> dict:
        self.sessions[session_id].append({"role": "user", "content": message})

        messages = [
            {"role": "system", "content": self.SYSTEM_PROMPT},
            *self.sessions[session_id],
        ]

        response = await self.client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=temperature,
        )

        content = response.choices[0].message.content
        self.sessions[session_id].append({"role": "assistant", "content": content})

        return {
            "content": content,
            "usage": {
                "prompt_tokens": response.usage.prompt_tokens,
                "completion_tokens": response.usage.completion_tokens,
            },
        }

    async def handle_message_stream(
        self, session_id: str, message: str, model: str, temperature: float
    ):
        self.sessions[session_id].append({"role": "user", "content": message})

        messages = [
            {"role": "system", "content": self.SYSTEM_PROMPT},
            *self.sessions[session_id],
        ]

        stream = await self.client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=temperature,
            stream=True,
        )

        full_content = ""
        async for chunk in stream:
            delta = chunk.choices[0].delta
            if delta.content:
                full_content += delta.content
                yield json.dumps({"content": delta.content})

        self.sessions[session_id].append({"role": "assistant", "content": full_content})

    def clear_session(self, session_id: str):
        self.sessions.pop(session_id, None)
```

### 8. pyproject.toml

```toml
[project]
name = "agent-api"
version = "0.1.0"
requires-python = ">=3.11"
dependencies = [
    "fastapi>=0.115",
    "uvicorn[standard]>=0.30",
    "openai>=1.0",
    "pydantic-settings>=2.0",
    "python-dotenv>=1.0",
]

[project.optional-dependencies]
dev = ["pytest>=8.0", "httpx>=0.27", "pytest-asyncio>=0.23"]
```

### 9. Running the Server

```bash
# Development
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000

# Production with multiple workers
uvicorn app.main:app --host 0.0.0.0 --port 8000 --workers 4
```

### 10. Testing with curl

```bash
# Health check
curl http://localhost:8000/health

# Chat
curl -X POST http://localhost:8000/api/v1/chat \
  -H "Content-Type: application/json" \
  -d '{"message": "Hello, what can you do?", "model": "gpt-4o"}'

# Streaming chat
curl -N -X POST http://localhost:8000/api/v1/chat/stream \
  -H "Content-Type: application/json" \
  -d '{"message": "Explain quantum computing", "session_id": "test-session"}'
```

### Best Practices

- **Use async**: FastAPI is built on ASGI — use `async def` and async clients for I/O-bound operations.
- **Validate inputs**: Pydantic models auto-validate request bodies; add `Field` constraints.
- **Session limits**: Implement a cap on stored sessions to prevent memory exhaustion.
- **Rate limiting**: Add middleware or use a reverse proxy (nginx) for rate limiting in production.
- **Authentication**: Add API key or JWT auth for production deployments.
- **Logging**: Use structured logging with request IDs for debugging.
