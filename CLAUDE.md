# Python AI Agent Skills

This repository contains a comprehensive set of Claude Code skills for building agentic AI workloads in Python. The skills cover everything from basic agent scaffolding to multi-agent architectures, framework integrations, and production deployment patterns.

## Skills Overview

### Core Agent Building

| Skill | File | Description |
|-------|------|-------------|
| Basic AI Agent | `python-ai-agent-basic.md` | Foundational agent with observe-plan-act loop and tool use |
| Tool Integration | `agent-tool-integration.md` | Adding callable tools (search, code execution, DB queries) to agents |
| Memory Management | `agent-memory-management.md` | Short-term context window + long-term persistent memory |
| System Prompt Design | `agent-system-prompt-design.md` | Crafting effective agent personas, constraints, and instructions |
| API Connection | `agent-api-connection.md` | Unified client for OpenAI, Anthropic, and Google model APIs |

### Multi-Agent Architectures

| Skill | File | Description |
|-------|------|-------------|
| Supervisor Pattern | `multi-agent-supervisor.md` | Hierarchical architecture with central orchestrator routing to workers |
| Swarm Pattern | `multi-agent-swarm.md` | Decentralized peer-to-peer agent handoffs |

### Framework Integrations

| Skill | File | Description |
|-------|------|-------------|
| LangChain | `agent-langchain.md` | ReAct agents, tool calling, memory, and RAG with LangChain |
| LangGraph | `agent-langgraph.md` | Graph-based workflows with state, conditional routing, human-in-the-loop |
| CrewAI | `agent-crewai.md` | Role-playing multi-agent teams with personas |
| AutoGen | `agent-autogen.md` | Conversational agents with sandboxed code execution |

### Deployment and APIs

| Skill | File | Description |
|-------|------|-------------|
| FastAPI Endpoint | `agent-fastapi-endpoint.md` | Production async REST API with streaming |
| Flask API | `agent-flask-api.md` | Lightweight REST API with HTML chat UI |
| MCP Server | `agent-mcp-server.md` | Model Context Protocol server for tool interoperability |

### Data and Infrastructure

| Skill | File | Description |
|-------|------|-------------|
| Database Integration | `agent-database-integration.md` | SQLite, SQLAlchemy ORM, and database tools for agents |
| Data Pipeline | `python-data-pipeline.md` | NumPy/Pandas ETL pipelines for agent data processing |
| RAG Pipeline | `agent-rag-pipeline.md` | Retrieval-Augmented Generation with vector search |
| Local Models | `agent-huggingface-local.md` | Deploy Hugging Face models locally (Mistral, Llama, Gemma) |

### Production Readiness

| Skill | File | Description |
|-------|------|-------------|
| Error Handling | `agent-error-handling.md` | Retry logic, rate limiting, loop detection, cost guards |
| Evaluation | `agent-evaluation.md` | Test suites for LLM accuracy, tool selection, and hallucination detection |

## Usage

These skills are automatically available to Claude Code when working in this repository. Reference a skill when asking Claude to build agent-related Python code.

## Coding Standards

- Python 3.11+ with type hints
- PEP 8 style (snake_case for functions/variables, CamelCase for classes)
- Docstrings on public functions (PEP 257)
- Never hardcode API keys — use `.env` files
- Structured error handling with specific exception types
