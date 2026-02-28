# Skill: Robust Error Handling for AI Agents

Implement production-grade error handling, retry logic, guardrails, and safety patterns for Python AI agents.

## When to Use
- User needs to make an agent production-ready with proper error handling
- User asks about retry logic, exponential backoff, or rate limiting
- User wants to prevent infinite loops, hallucinations, or runaway costs
- User needs guardrails and safety checks for agentic systems
- User is debugging agent failures or unpredictable behavior

## Instructions

AI agents face unique failure modes: hallucinations, infinite loops, compounding errors across iterations, unpredictable costs, and API rate limits. This skill addresses all of them.

### 1. Structured Error Handling

```python
from dataclasses import dataclass
from enum import Enum


class ErrorSeverity(Enum):
    LOW = "low"          # Recoverable, retry
    MEDIUM = "medium"    # Degraded, use fallback
    HIGH = "high"        # Critical, stop execution
    FATAL = "fatal"      # System error, alert


@dataclass
class AgentError:
    severity: ErrorSeverity
    message: str
    source: str  # Which component failed
    recoverable: bool
    details: dict | None = None


class AgentErrorHandler:
    """Centralized error handling for agent systems."""

    def __init__(self, max_errors: int = 10):
        self.errors: list[AgentError] = []
        self.max_errors = max_errors

    def handle(self, error: AgentError) -> str:
        self.errors.append(error)

        if len(self.errors) >= self.max_errors:
            raise RuntimeError(
                f"Agent exceeded maximum error count ({self.max_errors}). "
                f"Last error: {error.message}"
            )

        if error.severity == ErrorSeverity.FATAL:
            raise RuntimeError(f"Fatal agent error: {error.message}")

        if error.severity == ErrorSeverity.HIGH and not error.recoverable:
            raise RuntimeError(f"Unrecoverable error: {error.message}")

        return f"[{error.severity.value}] {error.source}: {error.message}"
```

### 2. Retry with Exponential Backoff

```python
import time
import logging
from functools import wraps
from typing import Callable, TypeVar

logger = logging.getLogger(__name__)
T = TypeVar("T")


def retry_with_backoff(
    max_retries: int = 4,
    base_delay: float = 2.0,
    max_delay: float = 60.0,
    retryable_exceptions: tuple = (Exception,),
):
    """Decorator for retry with exponential backoff."""

    def decorator(fn: Callable[..., T]) -> Callable[..., T]:
        @wraps(fn)
        def wrapper(*args, **kwargs) -> T:
            for attempt in range(max_retries + 1):
                try:
                    return fn(*args, **kwargs)
                except retryable_exceptions as e:
                    if attempt == max_retries:
                        logger.error(f"All {max_retries} retries exhausted for {fn.__name__}: {e}")
                        raise
                    delay = min(base_delay * (2 ** attempt), max_delay)
                    logger.warning(
                        f"{fn.__name__} attempt {attempt + 1} failed: {e}. "
                        f"Retrying in {delay:.1f}s..."
                    )
                    time.sleep(delay)
            return fn(*args, **kwargs)  # Shouldn't reach here
        return wrapper
    return decorator


# Usage
@retry_with_backoff(max_retries=4, base_delay=2.0)
def call_llm_api(messages: list[dict]) -> dict:
    """Call LLM API with automatic retry on failure."""
    response = client.chat.completions.create(
        model="gpt-4o",
        messages=messages,
    )
    return response
```

### 3. Rate Limiter

```python
import threading


class RateLimiter:
    """Token bucket rate limiter for API calls."""

    def __init__(self, calls_per_minute: int = 60):
        self.calls_per_minute = calls_per_minute
        self.interval = 60.0 / calls_per_minute
        self.last_call_time = 0.0
        self.lock = threading.Lock()

    def wait(self):
        """Block until it's safe to make the next call."""
        with self.lock:
            now = time.time()
            elapsed = now - self.last_call_time
            if elapsed < self.interval:
                sleep_time = self.interval - elapsed
                time.sleep(sleep_time)
            self.last_call_time = time.time()


# Usage
rate_limiter = RateLimiter(calls_per_minute=50)

def rate_limited_llm_call(messages):
    rate_limiter.wait()
    return call_llm_api(messages)
```

### 4. Loop Detection and Prevention

```python
class LoopGuard:
    """Detect and prevent infinite agent loops."""

    def __init__(self, max_iterations: int = 20, similarity_threshold: float = 0.9):
        self.max_iterations = max_iterations
        self.iteration_count = 0
        self.recent_actions: list[str] = []
        self.similarity_threshold = similarity_threshold

    def check(self, action: str) -> bool:
        """Check if the agent is stuck in a loop. Returns True if safe to continue."""
        self.iteration_count += 1

        if self.iteration_count > self.max_iterations:
            raise RuntimeError(
                f"Agent exceeded maximum iterations ({self.max_iterations})"
            )

        # Check for repeated actions
        self.recent_actions.append(action)
        if len(self.recent_actions) > 6:
            self.recent_actions.pop(0)

        # Detect repeating pattern
        if len(self.recent_actions) >= 4:
            last_two = self.recent_actions[-2:]
            prev_two = self.recent_actions[-4:-2]
            if last_two == prev_two:
                raise RuntimeError(
                    f"Agent stuck in loop. Repeated pattern: {last_two}"
                )

        return True

    def reset(self):
        self.iteration_count = 0
        self.recent_actions.clear()
```

### 5. Cost Tracking and Budget Guards

```python
@dataclass
class CostTracker:
    """Track and limit LLM API costs."""
    max_budget_usd: float = 1.0
    total_prompt_tokens: int = 0
    total_completion_tokens: int = 0
    total_calls: int = 0

    # Approximate costs per 1M tokens (update as prices change)
    PRICING = {
        "gpt-4o": {"input": 2.50, "output": 10.00},
        "gpt-4o-mini": {"input": 0.15, "output": 0.60},
        "claude-sonnet-4-20250514": {"input": 3.00, "output": 15.00},
        "claude-haiku-4-5-20251001": {"input": 0.80, "output": 4.00},
    }

    def record(self, model: str, prompt_tokens: int, completion_tokens: int):
        self.total_prompt_tokens += prompt_tokens
        self.total_completion_tokens += completion_tokens
        self.total_calls += 1

        cost = self.estimate_cost(model)
        if cost > self.max_budget_usd:
            raise RuntimeError(
                f"Agent exceeded cost budget: ${cost:.4f} > ${self.max_budget_usd:.2f}"
            )

    def estimate_cost(self, model: str) -> float:
        pricing = self.PRICING.get(model, {"input": 5.0, "output": 15.0})
        input_cost = (self.total_prompt_tokens / 1_000_000) * pricing["input"]
        output_cost = (self.total_completion_tokens / 1_000_000) * pricing["output"]
        return input_cost + output_cost

    @property
    def summary(self) -> dict:
        return {
            "total_calls": self.total_calls,
            "prompt_tokens": self.total_prompt_tokens,
            "completion_tokens": self.total_completion_tokens,
        }
```

### 6. Input/Output Guardrails

```python
import re


class Guardrails:
    """Safety checks for agent inputs and outputs."""

    # Patterns that should never appear in agent outputs
    BLOCKED_PATTERNS = [
        r"(?i)api[_-]?key\s*[:=]\s*\S+",
        r"(?i)password\s*[:=]\s*\S+",
        r"sk-[a-zA-Z0-9]{20,}",  # OpenAI API keys
        r"sk-ant-[a-zA-Z0-9]{20,}",  # Anthropic API keys
    ]

    @classmethod
    def validate_input(cls, text: str, max_length: int = 10000) -> str:
        """Validate and sanitize user input."""
        if not text or not text.strip():
            raise ValueError("Input cannot be empty")
        if len(text) > max_length:
            raise ValueError(f"Input exceeds maximum length ({max_length} chars)")
        return text.strip()

    @classmethod
    def validate_output(cls, text: str) -> str:
        """Check agent output for sensitive information."""
        for pattern in cls.BLOCKED_PATTERNS:
            if re.search(pattern, text):
                return "[OUTPUT REDACTED: Contained sensitive information]"
        return text

    @classmethod
    def validate_tool_args(cls, tool_name: str, args: dict) -> dict:
        """Validate arguments before passing to tools."""
        # Prevent path traversal
        if "file_path" in args:
            path = args["file_path"]
            if ".." in path or path.startswith("/etc") or path.startswith("/root"):
                raise ValueError(f"Blocked potentially dangerous path: {path}")

        # Prevent SQL injection in raw queries
        if "sql" in args:
            sql = args["sql"].upper()
            dangerous = ["DROP", "DELETE", "TRUNCATE", "ALTER", "GRANT"]
            for keyword in dangerous:
                if keyword in sql:
                    raise ValueError(f"Blocked dangerous SQL operation: {keyword}")

        return args
```

### 7. Resilient Agent Wrapper

```python
class ResilientAgent:
    """Agent wrapper with full error handling, retry, and cost tracking."""

    def __init__(self, agent, max_budget: float = 1.0, max_iterations: int = 20):
        self.agent = agent
        self.error_handler = AgentErrorHandler()
        self.loop_guard = LoopGuard(max_iterations=max_iterations)
        self.cost_tracker = CostTracker(max_budget_usd=max_budget)
        self.guardrails = Guardrails()

    def run(self, user_input: str) -> str:
        try:
            # Validate input
            clean_input = self.guardrails.validate_input(user_input)

            # Run agent
            result = self.agent.run(clean_input)

            # Validate output
            safe_result = self.guardrails.validate_output(result)

            return safe_result

        except RuntimeError as e:
            # Budget, loop, or max error exceeded
            return f"Agent stopped: {e}"
        except Exception as e:
            error = AgentError(
                severity=ErrorSeverity.HIGH,
                message=str(e),
                source="agent.run",
                recoverable=False,
            )
            self.error_handler.handle(error)
            return f"Agent encountered an error: {e}"
```

### Best Practices

- **Always set max iterations**: Prevent infinite agent loops with hard caps.
- **Budget guards**: Set cost limits before running agents, especially in development.
- **Exponential backoff**: Use 2s, 4s, 8s, 16s delays for API retries (never tight retry loops).
- **Validate at boundaries**: Check inputs from users and outputs from LLMs.
- **Redact secrets**: Scan agent outputs for API keys, passwords, and PII before returning.
- **Log everything**: Record all tool calls, errors, and costs for debugging and audit.
- **Fail gracefully**: Return helpful error messages rather than crashing silently.
- **Test failure modes**: Write tests for rate limits, timeouts, malformed responses, and empty inputs.
