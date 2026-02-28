# Skill: Build Agents with LangChain

Create AI agents using the LangChain framework with ReAct pattern, tools, memory, and document retrieval.

## When to Use
- User wants to build an agent using LangChain
- User needs a ReAct (Reason + Act) agent
- User asks about LangChain tools, chains, or agents
- User wants document-aware agents with RAG
- User needs chatbot functionality with memory

## Instructions

LangChain is a popular framework with extensive integrations, 50+ document loaders, and built-in memory management. It excels at chatbots and ReAct agents.

### 1. Installation

```bash
pip install langchain langchain-openai langchain-community lanchain-core python-dotenv
```

### 2. Basic ReAct Agent

The ReAct (Reason + Act) pattern has the agent think step-by-step, decide on an action, observe the result, then reason again.

```python
import os
from dotenv import load_dotenv

from langchain_openai import ChatOpenAI
from langchain.agents import AgentExecutor, create_react_agent
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.tools import tool

load_dotenv()

# Define tools
@tool
def calculator(expression: str) -> str:
    """Evaluate a mathematical expression. Input should be a valid Python math expression."""
    try:
        result = eval(expression, {"__builtins__": {}}, {})
        return str(result)
    except Exception as e:
        return f"Error: {e}"


@tool
def get_current_date() -> str:
    """Get today's date in YYYY-MM-DD format."""
    from datetime import date
    return date.today().isoformat()


# Create the LLM
llm = ChatOpenAI(model="gpt-4o", temperature=0.3)

# Define the prompt
prompt = ChatPromptTemplate.from_messages([
    ("system", (
        "You are a helpful assistant. Use your tools to answer questions accurately.\n\n"
        "You have access to the following tools:\n{tools}\n\n"
        "Use the following format:\n"
        "Question: the input question\n"
        "Thought: reason about what to do\n"
        "Action: the action to take, one of [{tool_names}]\n"
        "Action Input: the input to the action\n"
        "Observation: the result of the action\n"
        "... (repeat Thought/Action/Observation as needed)\n"
        "Thought: I now know the final answer\n"
        "Final Answer: the final answer"
    )),
    ("human", "{input}"),
    ("placeholder", "{agent_scratchpad}"),
])

# Assemble the agent
tools = [calculator, get_current_date]
agent = create_react_agent(llm, tools, prompt)
agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=True, max_iterations=10)

# Run
result = agent_executor.invoke({"input": "What is 2^10 + 3^5?"})
print(result["output"])
```

### 3. Tool-Calling Agent (Recommended for Modern Models)

```python
from langchain.agents import create_tool_calling_agent

prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant. Use tools when needed."),
    ("human", "{input}"),
    ("placeholder", "{agent_scratchpad}"),
])

agent = create_tool_calling_agent(llm, tools, prompt)
executor = AgentExecutor(agent=agent, tools=tools, verbose=True)

result = executor.invoke({"input": "What day is it and what is 365 * 24?"})
```

### 4. Agent with Conversation Memory

```python
from langchain.memory import ConversationBufferWindowMemory

memory = ConversationBufferWindowMemory(
    memory_key="chat_history",
    return_messages=True,
    k=20,  # Keep last 20 exchanges
)

prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant. Use tools when needed."),
    ("placeholder", "{chat_history}"),
    ("human", "{input}"),
    ("placeholder", "{agent_scratchpad}"),
])

agent = create_tool_calling_agent(llm, tools, prompt)
executor = AgentExecutor(
    agent=agent,
    tools=tools,
    memory=memory,
    verbose=True,
)

# Multi-turn conversation
executor.invoke({"input": "My name is Alice."})
executor.invoke({"input": "What's my name?"})  # Remembers "Alice"
```

### 5. Document-Aware Agent (RAG)

```python
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.document_loaders import TextLoader, PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.tools.retriever import create_retriever_tool

# Load and split documents
loader = PyPDFLoader("company_handbook.pdf")
docs = loader.load()

splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
chunks = splitter.split_documents(docs)

# Create vector store
embeddings = OpenAIEmbeddings()
vectorstore = FAISS.from_documents(chunks, embeddings)
retriever = vectorstore.as_retriever(search_kwargs={"k": 5})

# Create retriever tool
retriever_tool = create_retriever_tool(
    retriever,
    name="search_handbook",
    description="Search the company handbook for policies, procedures, and guidelines.",
)

# Add to agent
all_tools = [retriever_tool, calculator]
agent = create_tool_calling_agent(llm, all_tools, prompt)
executor = AgentExecutor(agent=agent, tools=all_tools, verbose=True)

result = executor.invoke({"input": "What is the vacation policy?"})
```

### 6. Custom Tool with Structured Input

```python
from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field


class WeatherInput(BaseModel):
    city: str = Field(description="City name")
    units: str = Field(default="celsius", description="Temperature units: celsius or fahrenheit")


def get_weather(city: str, units: str = "celsius") -> str:
    """Get current weather for a city."""
    # Replace with actual API call
    return f"Weather in {city}: 22°{'C' if units == 'celsius' else 'F'}, sunny"


weather_tool = StructuredTool.from_function(
    func=get_weather,
    name="get_weather",
    description="Get the current weather for a city.",
    args_schema=WeatherInput,
)
```

### 7. Using Different LLM Providers

```python
# Anthropic Claude
from langchain_anthropic import ChatAnthropic
llm = ChatAnthropic(model="claude-sonnet-4-20250514", temperature=0.3)

# Google Gemini
from langchain_google_genai import ChatGoogleGenerativeAI
llm = ChatGoogleGenerativeAI(model="gemini-2.0-flash", temperature=0.3)

# Local model via Ollama
from langchain_community.llms import Ollama
llm = Ollama(model="llama3")
```

### 8. Dependencies

```toml
[project]
dependencies = [
    "langchain>=0.3",
    "langchain-openai>=0.2",
    "langchain-anthropic>=0.2",
    "langchain-community>=0.3",
    "langchain-core>=0.3",
    "faiss-cpu>=1.8",
    "python-dotenv>=1.0",
]
```

### Best Practices

- **Use `create_tool_calling_agent`** over `create_react_agent` for models that support native function calling (GPT-4o, Claude, Gemini).
- **Set `max_iterations`** on `AgentExecutor` to prevent infinite loops.
- **Use `verbose=True`** during development to trace agent reasoning.
- **Use `ConversationBufferWindowMemory`** with a reasonable `k` to control context size.
- **Structured tools** with Pydantic schemas give the LLM better parameter guidance.
- **RAG tools** should chunk documents to 500-1000 tokens with 100-200 token overlap.
