# Skill: Evaluate and Test AI Agents

Implement comprehensive evaluation frameworks for AI agents covering LLM-level, system-level, and application-level testing.

## When to Use
- User wants to test or evaluate an AI agent
- User needs to measure agent accuracy, tool use, or performance
- User asks about LLM evaluation, benchmarking, or quality assurance
- User wants to detect hallucinations or assess agent reliability
- User needs automated testing for agentic systems

## Instructions

Agent evaluation operates at three layers:
1. **LLM Level**: Accuracy, toxicity, hallucination, instruction adherence
2. **Agent System Level**: Task decomposition, tool selection, retrieval, loop efficiency
3. **Application Level**: Latency, cost, error rates, UX

### 1. LLM-Level Evaluation

```python
import json
from dataclasses import dataclass


@dataclass
class EvalCase:
    input: str
    expected_output: str
    category: str = "general"
    metadata: dict | None = None


@dataclass
class EvalResult:
    case: EvalCase
    actual_output: str
    passed: bool
    score: float  # 0.0 to 1.0
    details: str = ""


class LLMEvaluator:
    """Evaluate LLM responses for accuracy and quality."""

    def __init__(self, llm_client):
        self.llm = llm_client

    def evaluate_exact_match(self, cases: list[EvalCase], agent) -> list[EvalResult]:
        """Deterministic check: does the output exactly match?"""
        results = []
        for case in cases:
            actual = agent.run(case.input)
            passed = actual.strip().lower() == case.expected_output.strip().lower()
            results.append(EvalResult(
                case=case,
                actual_output=actual,
                passed=passed,
                score=1.0 if passed else 0.0,
            ))
        return results

    def evaluate_contains(self, cases: list[EvalCase], agent) -> list[EvalResult]:
        """Check if expected content is contained in the output."""
        results = []
        for case in cases:
            actual = agent.run(case.input)
            passed = case.expected_output.lower() in actual.lower()
            results.append(EvalResult(
                case=case,
                actual_output=actual,
                passed=passed,
                score=1.0 if passed else 0.0,
            ))
        return results

    def evaluate_with_llm_judge(self, cases: list[EvalCase], agent) -> list[EvalResult]:
        """Use an LLM as a judge to evaluate response quality."""
        results = []
        for case in cases:
            actual = agent.run(case.input)

            judge_prompt = f"""Evaluate this AI response. Score from 0.0 to 1.0.

Question: {case.input}
Expected Answer: {case.expected_output}
Actual Answer: {actual}

Criteria:
- Factual accuracy (is it correct?)
- Completeness (does it fully answer the question?)
- Clarity (is it well-structured and understandable?)
- No hallucination (does it avoid fabricated information?)

Respond with JSON only:
{{"score": 0.0, "passed": false, "reasoning": "explanation"}}"""

            judge_response = self.llm.chat(
                messages=[{"role": "user", "content": judge_prompt}],
                temperature=0.1,
            )

            try:
                judgment = json.loads(judge_response.content)
                score = judgment["score"]
                passed = judgment["passed"]
                details = judgment.get("reasoning", "")
            except (json.JSONDecodeError, KeyError):
                score = 0.0
                passed = False
                details = f"Judge parse error: {judge_response.content}"

            results.append(EvalResult(
                case=case,
                actual_output=actual,
                passed=passed,
                score=score,
                details=details,
            ))
        return results
```

### 2. Agent System-Level Evaluation

```python
@dataclass
class AgentTrace:
    """Record of an agent's execution for evaluation."""
    input: str
    steps: list[dict]  # Each step: {"type": "thought"|"tool_call"|"observation", ...}
    final_output: str
    total_tokens: int
    total_time_ms: float
    tools_called: list[str]
    iterations: int


class AgentSystemEvaluator:
    """Evaluate agent behavior at the system level."""

    def evaluate_tool_selection(self, trace: AgentTrace, expected_tools: list[str]) -> dict:
        """Did the agent use the right tools?"""
        used = set(trace.tools_called)
        expected = set(expected_tools)

        precision = len(used & expected) / len(used) if used else 0
        recall = len(used & expected) / len(expected) if expected else 0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0

        return {
            "expected_tools": expected_tools,
            "actual_tools": trace.tools_called,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "unnecessary_calls": list(used - expected),
            "missed_calls": list(expected - used),
        }

    def evaluate_efficiency(self, trace: AgentTrace) -> dict:
        """How efficient was the agent's execution?"""
        return {
            "iterations": trace.iterations,
            "total_tokens": trace.total_tokens,
            "tokens_per_iteration": trace.total_tokens / max(trace.iterations, 1),
            "total_time_ms": trace.total_time_ms,
            "time_per_iteration_ms": trace.total_time_ms / max(trace.iterations, 1),
            "tool_calls": len(trace.tools_called),
        }

    def detect_loops(self, trace: AgentTrace) -> dict:
        """Detect if the agent got stuck in a repetitive loop."""
        tool_sequence = trace.tools_called
        loop_detected = False
        repeated_pattern = None

        # Check for repeated subsequences
        for pattern_len in range(1, len(tool_sequence) // 2 + 1):
            for start in range(len(tool_sequence) - pattern_len * 2 + 1):
                pattern = tool_sequence[start:start + pattern_len]
                next_seq = tool_sequence[start + pattern_len:start + pattern_len * 2]
                if pattern == next_seq:
                    loop_detected = True
                    repeated_pattern = pattern
                    break
            if loop_detected:
                break

        return {
            "loop_detected": loop_detected,
            "repeated_pattern": repeated_pattern,
            "total_iterations": trace.iterations,
        }
```

### 3. Hallucination Detection

```python
class HallucinationDetector:
    """Detect when an agent fabricates information."""

    def __init__(self, llm_client):
        self.llm = llm_client

    def check_faithfulness(self, context: str, response: str) -> dict:
        """Check if the response is faithful to the provided context."""
        prompt = f"""Analyze this AI response for hallucinations.

Context (ground truth):
{context}

AI Response:
{response}

For each claim in the response, determine if it is:
- SUPPORTED: Directly supported by the context
- NOT_SUPPORTED: Not mentioned in the context (potential hallucination)
- CONTRADICTED: Contradicts the context (definite hallucination)

Respond with JSON:
{{
    "claims": [
        {{"claim": "...", "verdict": "SUPPORTED|NOT_SUPPORTED|CONTRADICTED", "evidence": "..."}}
    ],
    "faithfulness_score": 0.0,
    "has_hallucinations": false
}}"""

        result = self.llm.chat(
            messages=[{"role": "user", "content": prompt}],
            temperature=0.1,
        )
        try:
            return json.loads(result.content)
        except json.JSONDecodeError:
            return {"error": "Failed to parse hallucination check", "raw": result.content}
```

### 4. Test Suite Framework

```python
import time
import pytest


class AgentTestSuite:
    """Reusable test suite for agent evaluation."""

    def __init__(self, agent, evaluator: LLMEvaluator):
        self.agent = agent
        self.evaluator = evaluator

    def run_suite(self, test_cases: list[EvalCase], method: str = "contains") -> dict:
        """Run a full evaluation suite and return aggregate metrics."""
        start = time.time()

        if method == "exact":
            results = self.evaluator.evaluate_exact_match(test_cases, self.agent)
        elif method == "contains":
            results = self.evaluator.evaluate_contains(test_cases, self.agent)
        elif method == "llm_judge":
            results = self.evaluator.evaluate_with_llm_judge(test_cases, self.agent)
        else:
            raise ValueError(f"Unknown method: {method}")

        elapsed = time.time() - start
        passed = sum(1 for r in results if r.passed)
        scores = [r.score for r in results]

        return {
            "total_cases": len(test_cases),
            "passed": passed,
            "failed": len(test_cases) - passed,
            "pass_rate": passed / len(test_cases) if test_cases else 0,
            "avg_score": sum(scores) / len(scores) if scores else 0,
            "min_score": min(scores) if scores else 0,
            "max_score": max(scores) if scores else 0,
            "elapsed_seconds": elapsed,
            "results": results,
        }

    def generate_report(self, suite_results: dict) -> str:
        """Generate a human-readable evaluation report."""
        lines = [
            "=" * 60,
            "AGENT EVALUATION REPORT",
            "=" * 60,
            f"Total test cases: {suite_results['total_cases']}",
            f"Passed: {suite_results['passed']}",
            f"Failed: {suite_results['failed']}",
            f"Pass rate: {suite_results['pass_rate']:.1%}",
            f"Average score: {suite_results['avg_score']:.2f}",
            f"Time: {suite_results['elapsed_seconds']:.1f}s",
            "-" * 60,
        ]

        for r in suite_results["results"]:
            status = "PASS" if r.passed else "FAIL"
            lines.append(f"[{status}] {r.case.input[:60]}... (score: {r.score:.2f})")
            if not r.passed:
                lines.append(f"  Expected: {r.case.expected_output[:80]}")
                lines.append(f"  Got:      {r.actual_output[:80]}")

        return "\n".join(lines)
```

### 5. Example Test Cases

```python
# Define test cases per category
FACTUAL_TESTS = [
    EvalCase("What is the capital of France?", "Paris", "geography"),
    EvalCase("What is 2 + 2?", "4", "math"),
    EvalCase("Who wrote Romeo and Juliet?", "Shakespeare", "literature"),
]

TOOL_USE_TESTS = [
    EvalCase(
        "What is 2^32?",
        "4294967296",
        "tool_use",
        metadata={"expected_tools": ["calculator"]},
    ),
]

INSTRUCTION_TESTS = [
    EvalCase(
        "List exactly 3 benefits of exercise.",
        "3 items",  # Judge checks for exactly 3 items
        "instruction_following",
    ),
]
```

### 6. Integration with pytest

```python
@pytest.fixture
def agent():
    return Agent(config=AgentConfig(model="gpt-4o", temperature=0))


@pytest.fixture
def evaluator(agent):
    return LLMEvaluator(agent.llm)


def test_factual_accuracy(agent, evaluator):
    suite = AgentTestSuite(agent, evaluator)
    results = suite.run_suite(FACTUAL_TESTS, method="contains")
    assert results["pass_rate"] >= 0.9, f"Pass rate too low: {results['pass_rate']:.1%}"


def test_tool_selection(agent):
    sys_eval = AgentSystemEvaluator()
    # Run agent and capture trace
    # ...
    tool_eval = sys_eval.evaluate_tool_selection(trace, expected_tools=["calculator"])
    assert tool_eval["recall"] == 1.0, f"Missed tools: {tool_eval['missed_calls']}"
```

### Evaluation Methods Comparison

| Method | Cost | Consistency | Quality | Best For |
|--------|------|-------------|---------|----------|
| Exact match | Free | 100% | Low (brittle) | Factual lookups |
| Contains | Free | 100% | Medium | Keyword verification |
| LLM-as-judge | $$ | ~85% | High | Nuanced quality |
| Human annotation | $$$$ | ~75% | Highest | Final validation |

### Best Practices

- **Use deterministic checks first**: They're free and perfectly consistent.
- **LLM-as-judge at temperature 0.1**: Low temperature reduces scoring variance.
- **Separate eval from training**: Never use eval results to fine-tune the same model being evaluated.
- **Test edge cases**: Empty inputs, very long inputs, adversarial prompts, multi-language inputs.
- **Track regressions**: Store eval results over time to detect quality degradation.
- **Cost awareness**: Budget for evaluation — LLM-as-judge calls add up at scale.
