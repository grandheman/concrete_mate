# Skill: Agent Memory Management

Implement short-term (context window) and long-term (persistent database) memory systems for Python AI agents.

## When to Use
- User wants an agent that remembers past conversations
- User needs to implement conversation history management
- User asks about context window management or token limits
- User wants cross-session memory or persistent agent memory
- User needs RAG-style memory retrieval for agents

## Instructions

LLMs are inherently stateless. Agents require three types of memory:
1. **Intrinsic Memory**: Pre-trained model weights (fixed, not managed by code)
2. **Short-Term Memory**: The context window, managed per session
3. **Long-Term Memory**: External storage for cross-session persistence

### 1. Short-Term Memory: Context Window Management

```python
import tiktoken
from dataclasses import dataclass, field


@dataclass
class Message:
    role: str
    content: str
    token_count: int = 0
    metadata: dict = field(default_factory=dict)


class ContextWindowManager:
    """Manages the conversation history within LLM context window limits."""

    def __init__(
        self,
        max_tokens: int = 128_000,
        reserved_for_response: int = 4096,
        model: str = "gpt-4o",
    ):
        self.max_tokens = max_tokens
        self.reserved = reserved_for_response
        self.available = max_tokens - reserved_for_response
        self.encoder = tiktoken.encoding_for_model(model)
        self.messages: list[Message] = []
        self._system_message: Message | None = None

    def set_system_prompt(self, content: str):
        tokens = len(self.encoder.encode(content))
        self._system_message = Message(role="system", content=content, token_count=tokens)

    def add_message(self, role: str, content: str):
        tokens = len(self.encoder.encode(content))
        msg = Message(role=role, content=content, token_count=tokens)
        self.messages.append(msg)
        self._trim_if_needed()

    def _trim_if_needed(self):
        """Remove oldest non-system messages when context window is exceeded."""
        while self._total_tokens() > self.available and len(self.messages) > 1:
            # Keep the most recent messages; remove oldest conversation turns
            self.messages.pop(0)

    def _total_tokens(self) -> int:
        total = sum(m.token_count for m in self.messages)
        if self._system_message:
            total += self._system_message.token_count
        return total

    def get_messages(self) -> list[dict]:
        """Return messages formatted for LLM API calls."""
        result = []
        if self._system_message:
            result.append({"role": "system", "content": self._system_message.content})
        result.extend({"role": m.role, "content": m.content} for m in self.messages)
        return result

    @property
    def token_usage(self) -> dict:
        used = self._total_tokens()
        return {
            "used": used,
            "available": self.available,
            "utilization": f"{used / self.available:.1%}",
        }
```

### 2. Sliding Window with Summarization

```python
class SummarizingContextManager(ContextWindowManager):
    """When context overflows, summarize old messages instead of dropping them."""

    def __init__(self, llm_client, **kwargs):
        super().__init__(**kwargs)
        self.llm = llm_client
        self.summaries: list[str] = []

    def _trim_if_needed(self):
        if self._total_tokens() <= self.available:
            return

        # Collect messages to summarize (oldest half)
        midpoint = len(self.messages) // 2
        old_messages = self.messages[:midpoint]
        self.messages = self.messages[midpoint:]

        # Summarize dropped messages
        conversation_text = "\n".join(
            f"{m.role}: {m.content}" for m in old_messages
        )
        summary = self._summarize(conversation_text)
        self.summaries.append(summary)

        # Prepend summary as context
        summary_content = "Previous conversation summary:\n" + "\n---\n".join(self.summaries)
        tokens = len(self.encoder.encode(summary_content))
        summary_msg = Message(role="system", content=summary_content, token_count=tokens)

        # Insert summary after system prompt
        self.messages.insert(0, summary_msg)

    def _summarize(self, text: str) -> str:
        response = self.llm.chat_completion(
            messages=[
                {"role": "system", "content": "Summarize this conversation concisely, preserving key facts and decisions."},
                {"role": "user", "content": text},
            ],
            temperature=0.3,
            max_tokens=500,
        )
        return response.choices[0].message.content
```

### 3. Long-Term Memory with SQLite + Embeddings

```python
import json
import sqlite3
import hashlib
from datetime import datetime


class LongTermMemory:
    """Persistent memory store using SQLite for cross-session recall."""

    def __init__(self, db_path: str = "agent_memory.db"):
        self.conn = sqlite3.connect(db_path)
        self.conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self):
        self.conn.executescript("""
            CREATE TABLE IF NOT EXISTS memories (
                id TEXT PRIMARY KEY,
                content TEXT NOT NULL,
                category TEXT DEFAULT 'general',
                importance REAL DEFAULT 0.5,
                created_at TEXT NOT NULL,
                last_accessed TEXT,
                access_count INTEGER DEFAULT 0,
                metadata TEXT DEFAULT '{}'
            );

            CREATE TABLE IF NOT EXISTS conversations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                timestamp TEXT NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_memories_category
                ON memories(category);
            CREATE INDEX IF NOT EXISTS idx_conversations_session
                ON conversations(session_id);
        """)
        self.conn.commit()

    def store(self, content: str, category: str = "general", importance: float = 0.5, metadata: dict | None = None):
        """Store a new memory."""
        memory_id = hashlib.sha256(content.encode()).hexdigest()[:16]
        now = datetime.utcnow().isoformat()
        self.conn.execute(
            """INSERT OR REPLACE INTO memories
               (id, content, category, importance, created_at, metadata)
               VALUES (?, ?, ?, ?, ?, ?)""",
            (memory_id, content, category, importance, now, json.dumps(metadata or {})),
        )
        self.conn.commit()
        return memory_id

    def recall(self, query: str, category: str | None = None, limit: int = 5) -> list[dict]:
        """Retrieve relevant memories using keyword matching."""
        sql = "SELECT * FROM memories WHERE content LIKE ?"
        params: list = [f"%{query}%"]
        if category:
            sql += " AND category = ?"
            params.append(category)
        sql += " ORDER BY importance DESC, access_count DESC LIMIT ?"
        params.append(limit)

        rows = self.conn.execute(sql, params).fetchall()

        # Update access counts
        for row in rows:
            self.conn.execute(
                "UPDATE memories SET access_count = access_count + 1, last_accessed = ? WHERE id = ?",
                (datetime.utcnow().isoformat(), row["id"]),
            )
        self.conn.commit()
        return [dict(r) for r in rows]

    def save_conversation(self, session_id: str, role: str, content: str):
        """Persist a conversation turn."""
        self.conn.execute(
            "INSERT INTO conversations (session_id, role, content, timestamp) VALUES (?, ?, ?, ?)",
            (session_id, role, content, datetime.utcnow().isoformat()),
        )
        self.conn.commit()

    def load_conversation(self, session_id: str) -> list[dict]:
        """Load a previous conversation by session ID."""
        rows = self.conn.execute(
            "SELECT role, content, timestamp FROM conversations WHERE session_id = ? ORDER BY id",
            (session_id,),
        ).fetchall()
        return [dict(r) for r in rows]

    def close(self):
        self.conn.close()
```

### 4. Semantic Memory with Embeddings

```python
import numpy as np
from openai import OpenAI


class SemanticMemory(LongTermMemory):
    """Extends long-term memory with vector similarity search using embeddings."""

    def __init__(self, db_path: str = "agent_memory.db"):
        super().__init__(db_path)
        self.client = OpenAI()
        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS embeddings (
                memory_id TEXT PRIMARY KEY,
                vector BLOB NOT NULL,
                FOREIGN KEY (memory_id) REFERENCES memories(id)
            )
        """)
        self.conn.commit()

    def store(self, content: str, **kwargs) -> str:
        memory_id = super().store(content, **kwargs)
        embedding = self._embed(content)
        self.conn.execute(
            "INSERT OR REPLACE INTO embeddings (memory_id, vector) VALUES (?, ?)",
            (memory_id, embedding.tobytes()),
        )
        self.conn.commit()
        return memory_id

    def semantic_recall(self, query: str, limit: int = 5) -> list[dict]:
        """Find memories by semantic similarity."""
        query_embedding = self._embed(query)

        rows = self.conn.execute(
            "SELECT e.memory_id, e.vector, m.content, m.category, m.importance "
            "FROM embeddings e JOIN memories m ON e.memory_id = m.id"
        ).fetchall()

        scored = []
        for row in rows:
            stored_vec = np.frombuffer(row["vector"], dtype=np.float64)
            similarity = np.dot(query_embedding, stored_vec) / (
                np.linalg.norm(query_embedding) * np.linalg.norm(stored_vec)
            )
            scored.append({**dict(row), "similarity": float(similarity)})

        scored.sort(key=lambda x: x["similarity"], reverse=True)
        return scored[:limit]

    def _embed(self, text: str) -> np.ndarray:
        response = self.client.embeddings.create(
            model="text-embedding-3-small",
            input=text,
        )
        return np.array(response.data[0].embedding)
```

### 5. Integrating Memory into the Agent

```python
class MemoryAgent(Agent):
    """Agent with both short-term context management and long-term memory."""

    def __init__(self, config=None, memory_db="agent_memory.db"):
        super().__init__(config)
        self.context = ContextWindowManager(model=self.config.model)
        self.memory = LongTermMemory(db_path=memory_db)
        self.session_id = str(uuid.uuid4())

        # Register memory as a tool the agent can use
        self.register_tool(
            tool_fn=self.memory.recall,
            name="recall_memory",
            description="Search long-term memory for previously stored information.",
            parameters={
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Search query"},
                    "category": {"type": "string", "description": "Optional category filter"},
                },
                "required": ["query"],
            },
        )

        self.register_tool(
            tool_fn=self.memory.store,
            name="store_memory",
            description="Store important information in long-term memory for future recall.",
            parameters={
                "type": "object",
                "properties": {
                    "content": {"type": "string", "description": "Information to remember"},
                    "category": {"type": "string", "description": "Category tag"},
                    "importance": {"type": "number", "description": "Importance from 0.0 to 1.0"},
                },
                "required": ["content"],
            },
        )
```

### Best Practices

- **Token counting**: Always count tokens accurately using `tiktoken` to prevent context overflow.
- **Summarization strategy**: Summarize old context rather than discarding it to preserve continuity.
- **Importance scoring**: Weight memories by relevance and access frequency for retrieval ranking.
- **Session isolation**: Use unique session IDs to keep conversation threads separate.
- **Cleanup**: Implement memory decay—lower importance of old, unaccessed memories over time.
- **Security**: Never store sensitive data (API keys, PII) in agent memory without encryption.
