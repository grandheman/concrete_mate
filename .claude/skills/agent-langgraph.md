# Skill: Build Workflow Agents with LangGraph

Create complex, multi-step agent workflows using LangGraph's directed graph architecture with state management, conditional routing, and human-in-the-loop support.

## When to Use
- User wants stateful, multi-step agent workflows
- User needs conditional branching in agent execution
- User asks about LangGraph, graph-based agents, or DAGs
- User wants human-in-the-loop approval steps
- User needs to pause and resume agent execution (checkpointing)

## Instructions

LangGraph models workflows as directed graphs where nodes are processing steps and edges define the flow. It supports advanced state management, checkpointing (pause/resume), and human intervention points.

### 1. Installation

```bash
pip install langgraph langchain-openai python-dotenv
```

### 2. Basic LangGraph Agent

```python
import json
from typing import Annotated, TypedDict

from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, AIMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode


# Define state
class AgentState(TypedDict):
    messages: Annotated[list, add_messages]


# Define tools
@tool
def search(query: str) -> str:
    """Search for information on a topic."""
    # Replace with actual search implementation
    return f"Search results for '{query}': [relevant information here]"


@tool
def calculator(expression: str) -> str:
    """Evaluate a math expression."""
    try:
        return str(eval(expression, {"__builtins__": {}}, {}))
    except Exception as e:
        return f"Error: {e}"


tools = [search, calculator]
llm = ChatOpenAI(model="gpt-4o", temperature=0.3).bind_tools(tools)


# Define nodes
def agent_node(state: AgentState) -> dict:
    """The main agent reasoning node."""
    response = llm.invoke(state["messages"])
    return {"messages": [response]}


def should_continue(state: AgentState) -> str:
    """Determine if the agent should continue or finish."""
    last_message = state["messages"][-1]
    if hasattr(last_message, "tool_calls") and last_message.tool_calls:
        return "tools"
    return END


# Build the graph
graph = StateGraph(AgentState)
graph.add_node("agent", agent_node)
graph.add_node("tools", ToolNode(tools))

graph.set_entry_point("agent")
graph.add_conditional_edges("agent", should_continue, {"tools": "tools", END: END})
graph.add_edge("tools", "agent")

# Compile
app = graph.compile()

# Run
result = app.invoke({
    "messages": [HumanMessage(content="What is 2^20 + 3^10?")]
})
print(result["messages"][-1].content)
```

### 3. Multi-Step Workflow with Conditional Routing

```python
class ResearchState(TypedDict):
    messages: Annotated[list, add_messages]
    research_topic: str
    research_data: str
    analysis: str
    report: str
    quality_score: float


def researcher_node(state: ResearchState) -> dict:
    """Gather information on the topic."""
    response = llm.invoke([
        {"role": "system", "content": "You are a research specialist. Gather key facts and data."},
        {"role": "user", "content": f"Research this topic thoroughly: {state['research_topic']}"},
    ])
    return {"research_data": response.content, "messages": [response]}


def analyst_node(state: ResearchState) -> dict:
    """Analyze the research data."""
    response = llm.invoke([
        {"role": "system", "content": "You are a data analyst. Identify trends and insights."},
        {"role": "user", "content": f"Analyze this research:\n{state['research_data']}"},
    ])
    return {"analysis": response.content, "messages": [response]}


def writer_node(state: ResearchState) -> dict:
    """Write the final report."""
    response = llm.invoke([
        {"role": "system", "content": "You are a professional report writer."},
        {"role": "user", "content": (
            f"Write an executive summary based on:\n"
            f"Research: {state['research_data']}\n"
            f"Analysis: {state['analysis']}"
        )},
    ])
    return {"report": response.content, "messages": [response]}


def quality_check_node(state: ResearchState) -> dict:
    """Evaluate report quality."""
    response = llm.invoke([
        {"role": "system", "content": (
            "Rate this report's quality from 0.0 to 1.0. "
            "Respond with ONLY a number."
        )},
        {"role": "user", "content": state["report"]},
    ])
    try:
        score = float(response.content.strip())
    except ValueError:
        score = 0.5
    return {"quality_score": score, "messages": [response]}


def route_after_quality(state: ResearchState) -> str:
    """Route based on quality score."""
    if state["quality_score"] >= 0.7:
        return "accept"
    return "revise"


# Build workflow
workflow = StateGraph(ResearchState)
workflow.add_node("researcher", researcher_node)
workflow.add_node("analyst", analyst_node)
workflow.add_node("writer", writer_node)
workflow.add_node("quality_check", quality_check_node)

workflow.set_entry_point("researcher")
workflow.add_edge("researcher", "analyst")
workflow.add_edge("analyst", "writer")
workflow.add_edge("writer", "quality_check")
workflow.add_conditional_edges(
    "quality_check",
    route_after_quality,
    {"accept": END, "revise": "writer"},
)

app = workflow.compile()
result = app.invoke({"research_topic": "Impact of AI on healthcare in 2025"})
print(result["report"])
```

### 4. Human-in-the-Loop

```python
from langgraph.checkpoint.memory import MemorySaver


def human_review_node(state: ResearchState) -> dict:
    """Placeholder node where execution pauses for human review."""
    # LangGraph pauses here via interrupt_before
    return state


workflow = StateGraph(ResearchState)
workflow.add_node("researcher", researcher_node)
workflow.add_node("human_review", human_review_node)
workflow.add_node("writer", writer_node)

workflow.set_entry_point("researcher")
workflow.add_edge("researcher", "human_review")
workflow.add_edge("human_review", "writer")
workflow.add_edge("writer", END)

# Compile with checkpointer for pause/resume
memory = MemorySaver()
app = workflow.compile(checkpointer=memory, interrupt_before=["human_review"])

# Run until pause point
config = {"configurable": {"thread_id": "review-1"}}
result = app.invoke({"research_topic": "Quantum computing"}, config=config)

# Human reviews the research_data...
print("Research to review:", result["research_data"])

# Resume after approval
result = app.invoke(None, config=config)
print("Final report:", result["report"])
```

### 5. Streaming Graph Execution

```python
async def stream_graph():
    async for event in app.astream(
        {"research_topic": "AI agents"},
        config={"configurable": {"thread_id": "stream-1"}},
    ):
        for node_name, output in event.items():
            print(f"\n--- {node_name} ---")
            if "messages" in output:
                print(output["messages"][-1].content[:200])
```

### 6. Dependencies

```toml
[project]
dependencies = [
    "langgraph>=0.2",
    "langchain-openai>=0.2",
    "langchain-core>=0.3",
    "python-dotenv>=1.0",
]
```

### Key Concepts

- **StateGraph**: The core abstraction. Nodes read/write to a shared typed state.
- **Conditional edges**: Route execution based on state values (like quality scores or classifications).
- **Checkpointing**: Save execution state to pause/resume later (essential for human-in-the-loop).
- **ToolNode**: Built-in node that automatically executes tool calls from LLM responses.
- **add_messages**: Annotation that appends messages rather than replacing them.

### When to Use LangGraph vs. LangChain

| Feature | LangChain AgentExecutor | LangGraph |
|---------|------------------------|-----------|
| Simple tool-calling | Best choice | Overkill |
| Multi-step workflows | Limited | Excellent |
| Conditional routing | No | Yes |
| Human-in-the-loop | No | Built-in |
| State management | Basic memory | Full typed state |
| Pause/resume | No | Checkpointing |
| Parallel execution | No | Yes (fan-out nodes) |
