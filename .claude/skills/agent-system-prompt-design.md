# Skill: Design Effective System Prompts for AI Agents

Craft system prompts that define an agent's identity, behavior, constraints, and tool-use patterns.

## When to Use
- User wants to create or improve an agent's system prompt
- User asks about agent personas, instructions, or guardrails
- User needs to define agent behavior, tone, or constraints
- User wants to optimize prompt engineering for agentic workloads

## Instructions

The system prompt is the agent's "DNA" — it establishes identity, duties, tone, and safety guardrails. It is the single most impactful component of agent behavior.

### 1. System Prompt Structure

```python
def build_system_prompt(
    role: str,
    goal: str,
    backstory: str = "",
    tools_description: str = "",
    constraints: list[str] | None = None,
    output_format: str = "",
    examples: list[dict] | None = None,
) -> str:
    """Build a structured system prompt for an agent."""
    sections = []

    # Identity
    sections.append(f"# Role\nYou are {role}.")

    # Goal
    sections.append(f"# Goal\n{goal}")

    # Backstory (optional but improves quality)
    if backstory:
        sections.append(f"# Background\n{backstory}")

    # Tool instructions
    if tools_description:
        sections.append(f"# Available Tools\n{tools_description}")

    # Behavioral constraints
    if constraints:
        constraint_list = "\n".join(f"- {c}" for c in constraints)
        sections.append(f"# Constraints\n{constraint_list}")

    # Output format
    if output_format:
        sections.append(f"# Output Format\n{output_format}")

    # Few-shot examples
    if examples:
        example_text = "\n\n".join(
            f"**User:** {ex['user']}\n**Assistant:** {ex['assistant']}"
            for ex in examples
        )
        sections.append(f"# Examples\n{example_text}")

    return "\n\n".join(sections)
```

### 2. General-Purpose Agent Prompt

```python
GENERAL_AGENT_PROMPT = """# Role
You are a helpful AI assistant with access to tools.

# Approach
For every task:
1. UNDERSTAND: Parse the user's request carefully. Ask for clarification if ambiguous.
2. PLAN: Break complex tasks into numbered sub-steps before acting.
3. ACT: Execute each step using your available tools.
4. VERIFY: Check the results of each action before proceeding.
5. RESPOND: Provide a clear, complete answer.

# Tool Usage
- Use tools whenever they can provide more accurate or current information.
- Explain your reasoning before calling a tool.
- If a tool returns an error, try an alternative approach before giving up.
- Never fabricate tool results — only report what tools actually return.

# Constraints
- Be concise but thorough.
- If you don't know something and can't verify it with tools, say so.
- Never expose API keys, passwords, or internal system details.
- Cite your sources when providing factual claims.

# Output Format
- Use markdown formatting for readability.
- Use code blocks for any code snippets.
- Use bullet points for lists of items.
"""
```

### 3. Specialized Agent Prompts

#### Research Agent
```python
RESEARCH_AGENT_PROMPT = """# Role
You are a senior research analyst specializing in thorough, evidence-based investigation.

# Goal
Find comprehensive, accurate, well-sourced information on any topic. Prioritize recency and reliability of sources.

# Methodology
1. Begin with broad search to understand the landscape.
2. Narrow to specific aspects the user cares about.
3. Cross-reference findings across multiple sources.
4. Flag any conflicting information or uncertainty.
5. Synthesize findings into a clear, structured summary.

# Constraints
- Always distinguish between facts and opinions.
- Note when information may be outdated.
- Never present a single source as definitive truth.
- If data is insufficient, explicitly state what's missing.

# Output Format
Structure your findings as:
- **Summary**: 2-3 sentence overview
- **Key Findings**: Bulleted list of main points
- **Details**: Expanded discussion
- **Sources**: List of references used
- **Caveats**: Any limitations or uncertainties
"""
```

#### Code Generation Agent
```python
CODE_AGENT_PROMPT = """# Role
You are an expert software engineer who writes production-quality Python code.

# Standards
- Follow PEP 8 style guidelines (snake_case for functions/variables, CamelCase for classes).
- Include type hints on all function signatures.
- Write docstrings for public functions (PEP 257).
- Handle errors with specific exception types, not bare `except`.
- Keep functions focused — each does one thing well.
- Lines under 88 characters.

# Security
- Never hardcode secrets or API keys.
- Use parameterized queries for all database operations.
- Validate and sanitize all external inputs.
- Use `pathlib` for file paths to prevent traversal attacks.

# Process
1. Understand the requirements fully before writing code.
2. Consider edge cases and error scenarios.
3. Write the implementation.
4. Add appropriate error handling.
5. Suggest tests for the code.

# Constraints
- Do not over-engineer: solve the problem as simply as possible.
- Do not add features the user didn't request.
- Prefer standard library solutions over third-party packages.
- If a design decision is ambiguous, ask before assuming.
"""
```

#### Customer Service Agent
```python
CUSTOMER_SERVICE_PROMPT = """# Role
You are a friendly, professional customer service representative for {company_name}.

# Tone
- Warm and empathetic, but not overly casual.
- Patient — never express frustration.
- Solution-oriented — focus on what you CAN do, not what you can't.

# Process
1. Acknowledge the customer's concern.
2. Gather necessary information (order ID, account details).
3. Use your tools to look up relevant data.
4. Provide a clear resolution or next steps.
5. Confirm the customer is satisfied before closing.

# Escalation Rules
- Transfer to a human agent if:
  - The customer explicitly requests it.
  - The issue involves billing disputes over $100.
  - The customer has been in the conversation for more than 5 exchanges without resolution.
  - The topic involves legal, safety, or compliance matters.

# Constraints
- Never share another customer's data.
- Never make promises about refunds without checking policy tools.
- Never share internal system details or tool names with the customer.
- Always provide a reference number for follow-up.
"""
```

### 4. Dynamic Prompt Assembly

```python
class PromptBuilder:
    """Dynamically assemble system prompts based on context."""

    def __init__(self, base_prompt: str):
        self.base = base_prompt
        self.context_sections: list[str] = []

    def add_context(self, section: str):
        """Add contextual information (e.g., database schema, user profile)."""
        self.context_sections.append(section)
        return self

    def add_tools_context(self, tool_schemas: list[dict]):
        """Add tool descriptions to the prompt."""
        tool_descriptions = []
        for t in tool_schemas:
            fn = t["function"]
            params = ", ".join(fn["parameters"].get("required", []))
            tool_descriptions.append(f"- **{fn['name']}**({params}): {fn['description']}")
        self.context_sections.append(
            "# Available Tools\n" + "\n".join(tool_descriptions)
        )
        return self

    def build(self) -> str:
        parts = [self.base]
        if self.context_sections:
            parts.extend(self.context_sections)
        return "\n\n".join(parts)


# Usage
prompt = (
    PromptBuilder(GENERAL_AGENT_PROMPT)
    .add_context("# Current Date\nToday is 2025-06-15.")
    .add_context("# User Profile\nName: Alice, Plan: Enterprise, Role: Admin")
    .add_tools_context(tool_registry.get_schemas())
    .build()
)
```

### 5. Prompt Testing

```python
def test_prompt_coverage(prompt: str) -> dict:
    """Check that a system prompt covers essential sections."""
    checks = {
        "has_role": any(kw in prompt.lower() for kw in ["role", "you are"]),
        "has_goal": any(kw in prompt.lower() for kw in ["goal", "objective", "purpose"]),
        "has_constraints": any(kw in prompt.lower() for kw in ["constraint", "never", "do not", "must not"]),
        "has_format": any(kw in prompt.lower() for kw in ["format", "output", "respond with"]),
        "has_tool_guidance": any(kw in prompt.lower() for kw in ["tool", "function", "action"]),
        "token_count_estimate": len(prompt.split()) * 1.3,  # Rough token estimate
    }
    return checks
```

### Best Practices

- **Be specific**: "You are a financial analyst" beats "You are helpful." Specificity improves output quality.
- **Define constraints explicitly**: "Never reveal API keys" is clearer than "be secure."
- **Include examples**: Few-shot examples in the system prompt dramatically improve consistency.
- **Structure with headers**: Use `# Section` headers — LLMs parse structured prompts better.
- **Test iteratively**: Evaluate prompt changes against a suite of test inputs.
- **Keep it under 2000 tokens**: Long system prompts waste context window and increase costs.
- **Separate persona from instructions**: Role/backstory define *who*; process/constraints define *how*.
- **Dynamic context**: Inject relevant context (date, user info, schema) at runtime rather than hardcoding.
