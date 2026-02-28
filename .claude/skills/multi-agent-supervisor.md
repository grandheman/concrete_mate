# Skill: Supervisor Multi-Agent Architecture

Build a hierarchical multi-agent system where a central supervisor routes tasks to specialized worker agents.

## When to Use
- User wants multiple specialized agents coordinated by a central orchestrator
- User needs a hierarchical agent architecture with clear routing
- User asks for a supervisor/manager agent pattern
- User wants controlled, debuggable multi-agent workflows

## Instructions

In the supervisor pattern, specialized worker agents communicate strictly with a central supervisor. The supervisor decides which worker handles each sub-task, collects results, and synthesizes the final answer. This approach has higher token overhead (routing transfers) but is easier to debug and control.

### 1. Project Structure

```
multi_agent/
├── supervisor.py        # Central routing supervisor
├── workers/
│   ├── __init__.py
│   ├── base.py          # Base worker interface
│   ├── researcher.py    # Research/search worker
│   ├── analyst.py       # Data analysis worker
│   ├── writer.py        # Content writing worker
│   └── coder.py         # Code generation worker
├── router.py            # Task classification/routing
└── main.py
```

### 2. Base Worker Interface

```python
from abc import ABC, abstractmethod
from dataclasses import dataclass


@dataclass
class WorkerResult:
    worker_name: str
    status: str  # "success", "error", "needs_escalation"
    content: str
    metadata: dict | None = None


class BaseWorker(ABC):
    """Base class for all specialized worker agents."""

    def __init__(self, name: str, llm_client, system_prompt: str):
        self.name = name
        self.llm = llm_client
        self.system_prompt = system_prompt
        self.tools = []

    @abstractmethod
    def execute(self, task: str, context: str = "") -> WorkerResult:
        """Execute a task and return the result."""
        ...

    def _call_llm(self, task: str, context: str = "") -> str:
        messages = [
            {"role": "system", "content": self.system_prompt},
        ]
        if context:
            messages.append({"role": "user", "content": f"Context:\n{context}"})
        messages.append({"role": "user", "content": task})

        response = self.llm.chat(messages=messages, tools=self.tools or None)
        return response.content
```

### 3. Specialized Workers

```python
# workers/researcher.py
class ResearchWorker(BaseWorker):
    def __init__(self, llm_client):
        super().__init__(
            name="researcher",
            llm_client=llm_client,
            system_prompt=(
                "You are a research specialist. Your job is to find, verify, "
                "and summarize information. Provide factual, well-sourced answers. "
                "Always cite your reasoning."
            ),
        )

    def execute(self, task: str, context: str = "") -> WorkerResult:
        try:
            result = self._call_llm(task, context)
            return WorkerResult(
                worker_name=self.name, status="success", content=result
            )
        except Exception as e:
            return WorkerResult(
                worker_name=self.name, status="error", content=str(e)
            )


# workers/analyst.py
class AnalystWorker(BaseWorker):
    def __init__(self, llm_client):
        super().__init__(
            name="analyst",
            llm_client=llm_client,
            system_prompt=(
                "You are a data analyst. Analyze data, identify trends, "
                "perform calculations, and present findings with clear "
                "reasoning and structured output."
            ),
        )

    def execute(self, task: str, context: str = "") -> WorkerResult:
        try:
            result = self._call_llm(task, context)
            return WorkerResult(
                worker_name=self.name, status="success", content=result
            )
        except Exception as e:
            return WorkerResult(
                worker_name=self.name, status="error", content=str(e)
            )


# workers/writer.py
class WriterWorker(BaseWorker):
    def __init__(self, llm_client):
        super().__init__(
            name="writer",
            llm_client=llm_client,
            system_prompt=(
                "You are a professional writer. Produce clear, well-structured "
                "content. Adapt your tone and style to the requested format "
                "(reports, emails, documentation, creative writing)."
            ),
        )

    def execute(self, task: str, context: str = "") -> WorkerResult:
        try:
            result = self._call_llm(task, context)
            return WorkerResult(
                worker_name=self.name, status="success", content=result
            )
        except Exception as e:
            return WorkerResult(
                worker_name=self.name, status="error", content=str(e)
            )


# workers/coder.py
class CoderWorker(BaseWorker):
    def __init__(self, llm_client):
        super().__init__(
            name="coder",
            llm_client=llm_client,
            system_prompt=(
                "You are an expert software engineer. Write clean, well-tested, "
                "production-quality code. Follow best practices and PEP 8. "
                "Always include error handling and type hints."
            ),
        )

    def execute(self, task: str, context: str = "") -> WorkerResult:
        try:
            result = self._call_llm(task, context)
            return WorkerResult(
                worker_name=self.name, status="success", content=result
            )
        except Exception as e:
            return WorkerResult(
                worker_name=self.name, status="error", content=str(e)
            )
```

### 4. Task Router

```python
import json


class TaskRouter:
    """Classifies incoming tasks and routes them to the appropriate worker."""

    ROUTING_PROMPT = """You are a task router. Given a task description, determine which specialist should handle it.

Available specialists:
- researcher: Finding information, fact-checking, web searches
- analyst: Data analysis, calculations, trend identification
- writer: Content creation, documentation, editing, summarization
- coder: Writing code, debugging, technical implementation

You may also split a complex task into sequential sub-tasks for different specialists.

Respond with JSON only:
{
    "tasks": [
        {"worker": "researcher", "task": "specific sub-task description", "depends_on": null},
        {"worker": "analyst", "task": "analyze the research results", "depends_on": 0}
    ]
}
"""

    def __init__(self, llm_client):
        self.llm = llm_client

    def route(self, user_task: str) -> list[dict]:
        response = self.llm.chat(
            messages=[
                {"role": "system", "content": self.ROUTING_PROMPT},
                {"role": "user", "content": user_task},
            ],
            temperature=0.2,
        )
        try:
            plan = json.loads(response.content)
            return plan["tasks"]
        except (json.JSONDecodeError, KeyError):
            # Fallback: send everything to researcher
            return [{"worker": "researcher", "task": user_task, "depends_on": None}]
```

### 5. Supervisor Orchestrator

```python
class Supervisor:
    """Central supervisor that orchestrates worker agents."""

    def __init__(self, llm_client):
        self.llm = llm_client
        self.router = TaskRouter(llm_client)
        self.workers = {
            "researcher": ResearchWorker(llm_client),
            "analyst": AnalystWorker(llm_client),
            "writer": WriterWorker(llm_client),
            "coder": CoderWorker(llm_client),
        }

    def run(self, user_task: str) -> str:
        # Step 1: Route the task
        task_plan = self.router.route(user_task)
        print(f"Task plan: {len(task_plan)} sub-tasks")

        # Step 2: Execute tasks in dependency order
        results: list[WorkerResult] = []
        for i, task_spec in enumerate(task_plan):
            worker_name = task_spec["worker"]
            task_description = task_spec["task"]
            depends_on = task_spec.get("depends_on")

            # Build context from dependent task results
            context = ""
            if depends_on is not None and depends_on < len(results):
                context = results[depends_on].content

            worker = self.workers.get(worker_name)
            if not worker:
                results.append(WorkerResult(
                    worker_name=worker_name,
                    status="error",
                    content=f"Unknown worker: {worker_name}",
                ))
                continue

            print(f"  [{i}] {worker_name}: {task_description[:80]}...")
            result = worker.execute(task_description, context)
            results.append(result)

            # Handle errors with escalation
            if result.status == "error":
                print(f"  [{i}] ERROR: {result.content}")

        # Step 3: Synthesize final response
        return self._synthesize(user_task, results)

    def _synthesize(self, original_task: str, results: list[WorkerResult]) -> str:
        """Combine worker results into a coherent final answer."""
        results_text = "\n\n".join(
            f"--- {r.worker_name} ({r.status}) ---\n{r.content}"
            for r in results
        )
        response = self.llm.chat(
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a supervisor synthesizing results from specialist workers. "
                        "Combine their outputs into a single, coherent response for the user. "
                        "Resolve any conflicts and present the final answer clearly."
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        f"Original task: {original_task}\n\n"
                        f"Worker results:\n{results_text}\n\n"
                        "Synthesize a final response."
                    ),
                },
            ],
            temperature=0.5,
        )
        return response.content
```

### 6. Usage

```python
from agent_api_connection import create_llm_client

llm = create_llm_client("openai", model="gpt-4o")
supervisor = Supervisor(llm)

result = supervisor.run(
    "Research the latest trends in renewable energy, analyze the market data, "
    "and write a brief executive summary report."
)
print(result)
```

### Trade-offs

| Aspect | Supervisor Pattern |
|--------|-------------------|
| Debuggability | High — all routing is centralized and logged |
| Token cost | Higher — supervisor sees all inputs/outputs |
| Latency | Higher — sequential routing through supervisor |
| Control | High — supervisor can reject/redirect tasks |
| Scalability | Add new workers by subclassing BaseWorker |
| Error handling | Centralized — supervisor manages retries |
