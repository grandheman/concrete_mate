# Skill: Swarm Multi-Agent Architecture

Build a decentralized multi-agent system where agents interact and hand off tasks directly to one another.

## When to Use
- User wants a flat, peer-to-peer multi-agent system
- User needs agents that can directly delegate to each other
- User asks about swarm intelligence or decentralized agent architectures
- User wants lower latency multi-agent coordination (no central bottleneck)

## Instructions

In the swarm pattern, specialized agents interact and pass tasks directly to one another without routing through a central supervisor. Each agent decides which peer to hand off to next. This reduces transfer overhead but increases complexity in tracking execution paths.

### 1. Swarm Agent Definition

```python
import json
from dataclasses import dataclass, field
from typing import Callable


@dataclass
class SwarmAgent:
    """A single agent in a swarm that can hand off to peers."""
    name: str
    system_prompt: str
    tools: list[dict] = field(default_factory=list)
    tool_functions: dict[str, Callable] = field(default_factory=dict)

    def register_tool(self, fn: Callable, name: str, description: str, parameters: dict):
        self.tool_functions[name] = fn
        self.tools.append({
            "type": "function",
            "function": {
                "name": name,
                "description": description,
                "parameters": parameters,
            },
        })


@dataclass
class HandoffResult:
    """Result that triggers a handoff to another agent."""
    target_agent: str
    context: str
    reason: str


@dataclass
class SwarmResponse:
    """Final response from the swarm."""
    content: str
    agent_name: str
    handoff_chain: list[str]
```

### 2. Swarm Orchestrator

```python
class Swarm:
    """Decentralized multi-agent swarm where agents hand off tasks to peers."""

    HANDOFF_TOOL_NAME = "transfer_to_agent"

    def __init__(self, llm_client, max_handoffs: int = 10):
        self.llm = llm_client
        self.agents: dict[str, SwarmAgent] = {}
        self.max_handoffs = max_handoffs

    def add_agent(self, agent: SwarmAgent):
        """Register an agent in the swarm."""
        # Inject the handoff tool into every agent
        handoff_tool = {
            "type": "function",
            "function": {
                "name": self.HANDOFF_TOOL_NAME,
                "description": (
                    f"Transfer the conversation to another agent. "
                    f"Available agents: {', '.join(name for name in self.agents if name != agent.name)}. "
                    f"Use this when the task falls outside your expertise."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "target_agent": {
                            "type": "string",
                            "description": "Name of the agent to transfer to",
                        },
                        "context": {
                            "type": "string",
                            "description": "Summary of what you've done and what the next agent should do",
                        },
                    },
                    "required": ["target_agent", "context"],
                },
            },
        }
        agent.tools.append(handoff_tool)
        self.agents[agent.name] = agent
        # Update handoff descriptions for all agents to know about new peers
        self._refresh_handoff_descriptions()

    def _refresh_handoff_descriptions(self):
        agent_names = list(self.agents.keys())
        for name, agent in self.agents.items():
            peers = [n for n in agent_names if n != name]
            for tool in agent.tools:
                if tool["function"]["name"] == self.HANDOFF_TOOL_NAME:
                    tool["function"]["description"] = (
                        f"Transfer the conversation to another agent. "
                        f"Available agents: {', '.join(peers)}. "
                        f"Use this when the task falls outside your expertise."
                    )

    def run(self, user_input: str, starting_agent: str) -> SwarmResponse:
        """Execute the swarm starting from the specified agent."""
        if starting_agent not in self.agents:
            raise ValueError(f"Unknown agent: {starting_agent}")

        current_agent = self.agents[starting_agent]
        conversation = [{"role": "user", "content": user_input}]
        handoff_chain = [current_agent.name]

        for step in range(self.max_handoffs):
            # Build messages with agent's system prompt
            messages = [
                {"role": "system", "content": current_agent.system_prompt}
            ] + conversation

            # Call LLM
            response = self.llm.chat(
                messages=messages,
                tools=current_agent.tools if current_agent.tools else None,
            )

            # No tool calls → final answer
            if not response.tool_calls:
                return SwarmResponse(
                    content=response.content,
                    agent_name=current_agent.name,
                    handoff_chain=handoff_chain,
                )

            # Process tool calls
            for tc in response.tool_calls:
                if tc["name"] == self.HANDOFF_TOOL_NAME:
                    args = json.loads(tc["arguments"])
                    target = args["target_agent"]
                    context = args["context"]

                    if target not in self.agents:
                        conversation.append({
                            "role": "tool",
                            "content": f"Error: agent '{target}' not found",
                            "tool_call_id": tc["id"],
                        })
                        continue

                    # Hand off: switch agent, inject context
                    current_agent = self.agents[target]
                    handoff_chain.append(current_agent.name)
                    conversation.append({
                        "role": "user",
                        "content": f"[Handoff from {handoff_chain[-2]}]: {context}",
                    })
                    break  # Start new iteration with new agent
                else:
                    # Execute regular tool
                    fn = current_agent.tool_functions.get(tc["name"])
                    if fn:
                        args = json.loads(tc["arguments"])
                        result = fn(**args)
                        conversation.append({
                            "role": "assistant",
                            "content": response.content or "",
                        })
                        conversation.append({
                            "role": "tool",
                            "content": json.dumps(result),
                            "tool_call_id": tc["id"],
                        })
                    else:
                        conversation.append({
                            "role": "tool",
                            "content": f"Error: unknown tool '{tc['name']}'",
                            "tool_call_id": tc["id"],
                        })

        return SwarmResponse(
            content="Swarm reached maximum handoffs without a final answer.",
            agent_name=current_agent.name,
            handoff_chain=handoff_chain,
        )
```

### 3. Creating a Swarm

```python
# Create specialized agents
triage_agent = SwarmAgent(
    name="triage",
    system_prompt=(
        "You are a triage agent. Analyze the user's request and determine "
        "which specialist should handle it. Transfer to the appropriate agent. "
        "Never try to answer questions yourself — always delegate."
    ),
)

sales_agent = SwarmAgent(
    name="sales",
    system_prompt=(
        "You are a sales specialist. Help users with product information, "
        "pricing, and purchase decisions. If the user has a technical issue, "
        "transfer to the support agent."
    ),
)

support_agent = SwarmAgent(
    name="support",
    system_prompt=(
        "You are a technical support specialist. Help users troubleshoot "
        "issues, walk them through solutions, and escalate billing issues "
        "to the sales agent."
    ),
)

# Build the swarm
swarm = Swarm(llm_client=create_llm_client("openai"))
swarm.add_agent(triage_agent)
swarm.add_agent(sales_agent)
swarm.add_agent(support_agent)

# Run
result = swarm.run(
    user_input="My subscription isn't working and I want to know about upgrading.",
    starting_agent="triage",
)
print(f"Final agent: {result.agent_name}")
print(f"Handoff chain: {' → '.join(result.handoff_chain)}")
print(f"Response: {result.content}")
```

### 4. Adding Custom Tools to Swarm Agents

```python
def lookup_order(order_id: str) -> dict:
    """Look up an order by ID."""
    # In production, query a database
    return {"order_id": order_id, "status": "shipped", "eta": "2 days"}


sales_agent.register_tool(
    fn=lookup_order,
    name="lookup_order",
    description="Look up order status by order ID.",
    parameters={
        "type": "object",
        "properties": {
            "order_id": {"type": "string", "description": "The order ID to look up"}
        },
        "required": ["order_id"],
    },
)
```

### Trade-offs

| Aspect | Swarm Pattern |
|--------|--------------|
| Debuggability | Lower — handoff paths can be unpredictable |
| Token cost | Lower — no central supervisor re-processing |
| Latency | Lower — direct peer-to-peer transfers |
| Control | Lower — agents decide their own routing |
| Scalability | Easy to add agents; complexity grows with connections |
| Error handling | Distributed — each agent handles its own errors |

### When to Use Supervisor vs. Swarm

- **Supervisor**: Mission-critical tasks, regulated industries, when you need audit trails and deterministic routing.
- **Swarm**: Customer service flows, creative tasks, exploratory workflows where flexibility and speed matter more than strict control.
