# Skill: Build Multi-Agent Teams with CrewAI

Create role-playing multi-agent systems using CrewAI where agents with distinct personas collaborate on tasks.

## When to Use
- User wants agents with defined roles working together as a team
- User asks about CrewAI or role-based multi-agent systems
- User needs agents like "researcher", "analyst", "writer" collaborating
- User wants dynamic task delegation between specialized agents

## Instructions

CrewAI assigns agents distinct roles with backstories, goals, and tools. Agents collaborate through a crew that manages task execution order and inter-agent communication.

### 1. Installation

```bash
pip install crewai crewai-tools python-dotenv
```

### 2. Basic CrewAI Setup

```python
import os
from dotenv import load_dotenv

from crewai import Agent, Task, Crew, Process

load_dotenv()

# Define Agents with roles and personas
researcher = Agent(
    role="Senior Research Analyst",
    goal="Find comprehensive, accurate information on the given topic",
    backstory=(
        "You are an expert research analyst with 15 years of experience. "
        "You are meticulous about facts and always cross-reference sources. "
        "You specialize in synthesizing complex information into clear summaries."
    ),
    verbose=True,
    allow_delegation=True,
    llm="gpt-4o",
)

analyst = Agent(
    role="Data Analyst",
    goal="Analyze data and identify key trends, patterns, and insights",
    backstory=(
        "You are a quantitative analyst with deep expertise in statistical "
        "analysis and data interpretation. You excel at finding actionable "
        "insights in complex datasets."
    ),
    verbose=True,
    allow_delegation=False,
    llm="gpt-4o",
)

writer = Agent(
    role="Technical Writer",
    goal="Create clear, engaging, well-structured content from research and analysis",
    backstory=(
        "You are an award-winning technical writer who makes complex topics "
        "accessible. You write concise executive summaries and detailed reports "
        "with clear structure and actionable conclusions."
    ),
    verbose=True,
    allow_delegation=False,
    llm="gpt-4o",
)
```

### 3. Define Tasks

```python
# Tasks are assigned to specific agents
research_task = Task(
    description=(
        "Research the topic: {topic}\n\n"
        "Provide a comprehensive analysis including:\n"
        "1. Current state and key developments\n"
        "2. Major players and stakeholders\n"
        "3. Recent data and statistics\n"
        "4. Challenges and opportunities"
    ),
    expected_output="A detailed research report with facts, data points, and source references.",
    agent=researcher,
)

analysis_task = Task(
    description=(
        "Analyze the research findings and identify:\n"
        "1. Key trends and patterns\n"
        "2. Market opportunities\n"
        "3. Risk factors\n"
        "4. Quantitative projections where possible"
    ),
    expected_output="An analytical report with data-driven insights and trend analysis.",
    agent=analyst,
    context=[research_task],  # This task depends on research results
)

writing_task = Task(
    description=(
        "Write a professional executive summary that:\n"
        "1. Synthesizes research and analysis findings\n"
        "2. Highlights key takeaways\n"
        "3. Provides actionable recommendations\n"
        "4. Is under 500 words"
    ),
    expected_output="A polished executive summary suitable for C-level stakeholders.",
    agent=writer,
    context=[research_task, analysis_task],
)
```

### 4. Create and Run the Crew

```python
# Sequential process: tasks run in order
crew = Crew(
    agents=[researcher, analyst, writer],
    tasks=[research_task, analysis_task, writing_task],
    process=Process.sequential,
    verbose=True,
)

result = crew.kickoff(inputs={"topic": "AI agents in enterprise software 2025"})
print(result)
```

### 5. Hierarchical Process (Manager-Directed)

```python
# A manager agent automatically orchestrates the crew
crew = Crew(
    agents=[researcher, analyst, writer],
    tasks=[research_task, analysis_task, writing_task],
    process=Process.hierarchical,
    manager_llm="gpt-4o",
    verbose=True,
)

result = crew.kickoff(inputs={"topic": "Renewable energy market trends"})
```

### 6. Adding Custom Tools

```python
from crewai_tools import tool


@tool("Web Search")
def web_search(query: str) -> str:
    """Search the web for current information on a topic."""
    import requests
    # Replace with actual search API
    return f"Search results for: {query}"


@tool("Read File")
def read_file(file_path: str) -> str:
    """Read the contents of a local file."""
    from pathlib import Path
    path = Path(file_path)
    if not path.exists():
        return f"File not found: {file_path}"
    return path.read_text()


# Assign tools to agents
researcher_with_tools = Agent(
    role="Senior Research Analyst",
    goal="Find comprehensive, accurate information",
    backstory="Expert researcher with web access.",
    tools=[web_search, read_file],
    verbose=True,
    llm="gpt-4o",
)
```

### 7. Output as Pydantic Model

```python
from pydantic import BaseModel, Field


class ExecutiveSummary(BaseModel):
    title: str = Field(description="Report title")
    key_findings: list[str] = Field(description="Top 3-5 key findings")
    recommendations: list[str] = Field(description="Actionable recommendations")
    conclusion: str = Field(description="Brief concluding statement")


writing_task = Task(
    description="Write an executive summary from the research and analysis.",
    expected_output="Structured executive summary.",
    agent=writer,
    context=[research_task, analysis_task],
    output_pydantic=ExecutiveSummary,
)

result = crew.kickoff(inputs={"topic": "Edge AI deployment"})
# result.pydantic gives you the structured output
```

### 8. Dependencies

```toml
[project]
dependencies = [
    "crewai>=0.80",
    "crewai-tools>=0.14",
    "python-dotenv>=1.0",
]
```

### Best Practices

- **Detailed backstories**: Give agents rich persona descriptions — this significantly improves output quality.
- **Clear expected_output**: Tell each task exactly what format and content to produce.
- **Task context**: Use `context=[previous_task]` to chain task outputs as inputs.
- **allow_delegation**: Set `True` only for agents that should be able to delegate sub-tasks to others.
- **Sequential vs. Hierarchical**: Use sequential for predictable pipelines; hierarchical when the manager should dynamically assign work.
- **Verbose mode**: Enable during development to trace agent reasoning and delegation.
- **Structured output**: Use `output_pydantic` for tasks that feed into downstream systems.
