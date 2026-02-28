# Skill: Build a RAG Pipeline for AI Agents

Create Retrieval-Augmented Generation (RAG) pipelines that give agents access to custom knowledge bases.

## When to Use
- User wants an agent that can answer questions from documents
- User needs to build a knowledge base from PDFs, text files, or web pages
- User asks about RAG, vector databases, or semantic search
- User wants to reduce hallucinations by grounding agents in source documents

## Instructions

RAG augments an LLM's knowledge by retrieving relevant documents from a vector store before generating a response. This grounds the agent in factual source material.

### 1. RAG Pipeline Architecture

```
Documents → Chunking → Embedding → Vector Store
                                        ↓
User Query → Embed Query → Similarity Search → Top-K Chunks
                                                    ↓
                                    LLM (System Prompt + Chunks + Query) → Response
```

### 2. Document Loading and Chunking

```python
from pathlib import Path


def load_text_files(directory: str, glob_pattern: str = "**/*.txt") -> list[dict]:
    """Load text files from a directory."""
    documents = []
    for path in Path(directory).glob(glob_pattern):
        content = path.read_text(encoding="utf-8")
        documents.append({
            "content": content,
            "source": str(path),
            "metadata": {"file_name": path.name, "file_size": path.stat().st_size},
        })
    return documents


def chunk_text(
    text: str,
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
) -> list[str]:
    """Split text into overlapping chunks."""
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size

        # Try to break at a sentence boundary
        if end < len(text):
            # Look for sentence end within last 20% of chunk
            search_start = end - chunk_size // 5
            last_period = text.rfind(".", search_start, end)
            last_newline = text.rfind("\n", search_start, end)
            break_point = max(last_period, last_newline)
            if break_point > search_start:
                end = break_point + 1

        chunks.append(text[start:end].strip())
        start = end - chunk_overlap

    return [c for c in chunks if c]  # Filter empty chunks


def process_documents(documents: list[dict], chunk_size: int = 1000) -> list[dict]:
    """Chunk documents and preserve metadata."""
    chunks = []
    for doc in documents:
        text_chunks = chunk_text(doc["content"], chunk_size=chunk_size)
        for i, chunk in enumerate(text_chunks):
            chunks.append({
                "content": chunk,
                "source": doc["source"],
                "chunk_index": i,
                "metadata": doc.get("metadata", {}),
            })
    return chunks
```

### 3. Vector Store with FAISS

```python
import json
import numpy as np
from openai import OpenAI


class VectorStore:
    """Simple vector store using FAISS for similarity search."""

    def __init__(self, embedding_model: str = "text-embedding-3-small"):
        self.client = OpenAI()
        self.embedding_model = embedding_model
        self.embeddings: np.ndarray | None = None
        self.documents: list[dict] = []

    def _embed(self, texts: list[str]) -> np.ndarray:
        """Get embeddings for a list of texts."""
        response = self.client.embeddings.create(
            model=self.embedding_model,
            input=texts,
        )
        return np.array([d.embedding for d in response.data], dtype=np.float32)

    def add_documents(self, documents: list[dict], batch_size: int = 100):
        """Add documents to the vector store."""
        all_embeddings = []
        for i in range(0, len(documents), batch_size):
            batch = documents[i:i + batch_size]
            texts = [doc["content"] for doc in batch]
            embeddings = self._embed(texts)
            all_embeddings.append(embeddings)
            print(f"Embedded {min(i + batch_size, len(documents))}/{len(documents)} documents")

        self.embeddings = np.vstack(all_embeddings)
        self.documents = documents

    def search(self, query: str, top_k: int = 5) -> list[dict]:
        """Find the most relevant documents for a query."""
        query_embedding = self._embed([query])[0]

        # Cosine similarity
        norms = np.linalg.norm(self.embeddings, axis=1)
        query_norm = np.linalg.norm(query_embedding)
        similarities = self.embeddings @ query_embedding / (norms * query_norm)

        # Top-K indices
        top_indices = np.argsort(similarities)[::-1][:top_k]

        results = []
        for idx in top_indices:
            results.append({
                **self.documents[idx],
                "similarity": float(similarities[idx]),
            })
        return results

    def save(self, path: str):
        """Save vector store to disk."""
        np.save(f"{path}.npy", self.embeddings)
        with open(f"{path}.json", "w") as f:
            json.dump(self.documents, f)

    def load(self, path: str):
        """Load vector store from disk."""
        self.embeddings = np.load(f"{path}.npy")
        with open(f"{path}.json") as f:
            self.documents = json.load(f)
```

### 4. RAG Agent

```python
class RAGAgent:
    """Agent that retrieves relevant context before answering."""

    SYSTEM_PROMPT = """You are a knowledgeable assistant that answers questions based on the provided context.

Rules:
- ONLY use information from the provided context to answer questions.
- If the context doesn't contain enough information, say "I don't have enough information to answer that."
- Always cite which source document your answer comes from.
- Never fabricate information not present in the context."""

    def __init__(self, vector_store: VectorStore, llm_model: str = "gpt-4o"):
        self.vector_store = vector_store
        self.client = OpenAI()
        self.model = llm_model

    def answer(self, question: str, top_k: int = 5) -> dict:
        """Answer a question using RAG."""
        # Retrieve relevant chunks
        results = self.vector_store.search(question, top_k=top_k)

        # Build context from retrieved chunks
        context_parts = []
        sources = []
        for i, r in enumerate(results):
            context_parts.append(
                f"[Source {i + 1}: {r['source']}]\n{r['content']}"
            )
            sources.append({
                "source": r["source"],
                "similarity": r["similarity"],
                "chunk_index": r.get("chunk_index", 0),
            })

        context = "\n\n---\n\n".join(context_parts)

        # Generate answer
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": self.SYSTEM_PROMPT},
                {"role": "user", "content": (
                    f"Context:\n{context}\n\n"
                    f"Question: {question}"
                )},
            ],
            temperature=0.3,
        )

        return {
            "answer": response.choices[0].message.content,
            "sources": sources,
            "chunks_used": len(results),
        }
```

### 5. Full Pipeline Usage

```python
# Step 1: Load documents
docs = load_text_files("./knowledge_base")
print(f"Loaded {len(docs)} documents")

# Step 2: Chunk documents
chunks = process_documents(docs, chunk_size=1000)
print(f"Created {len(chunks)} chunks")

# Step 3: Build vector store
store = VectorStore()
store.add_documents(chunks)
store.save("vector_store")  # Persist to disk

# Step 4: Create RAG agent
agent = RAGAgent(vector_store=store)

# Step 5: Ask questions
result = agent.answer("What is the company's vacation policy?")
print(f"Answer: {result['answer']}")
print(f"Sources: {result['sources']}")
```

### 6. RAG as an Agent Tool

```python
def create_rag_tool(vector_store: VectorStore) -> dict:
    """Create a RAG search tool for use with any agent."""

    def search_knowledge_base(query: str, num_results: int = 5) -> dict:
        results = vector_store.search(query, top_k=num_results)
        return {
            "results": [
                {
                    "content": r["content"][:500],
                    "source": r["source"],
                    "relevance": round(r["similarity"], 3),
                }
                for r in results
            ]
        }

    return {
        "function": search_knowledge_base,
        "schema": {
            "type": "function",
            "function": {
                "name": "search_knowledge_base",
                "description": (
                    "Search the knowledge base for information relevant to a query. "
                    "Use this before answering questions about company policies, "
                    "procedures, or domain-specific topics."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string", "description": "Search query"},
                        "num_results": {
                            "type": "integer",
                            "description": "Number of results (default 5)",
                            "default": 5,
                        },
                    },
                    "required": ["query"],
                },
            },
        },
    }
```

### 7. Dependencies

```toml
[project]
dependencies = [
    "openai>=1.0",
    "numpy>=1.26",
    "python-dotenv>=1.0",
]

[project.optional-dependencies]
pdf = ["pypdf>=4.0"]
faiss = ["faiss-cpu>=1.8"]
```

### Best Practices

- **Chunk size 500-1000 tokens** with 100-200 token overlap for best retrieval quality.
- **Break at sentence boundaries**: Don't split mid-sentence — it degrades retrieval quality.
- **Top-K of 3-5**: More chunks = more context but also more noise and cost.
- **Temperature 0.3 or lower**: For RAG answers, low temperature prevents the model from "improvising."
- **Always cite sources**: Include source metadata in the response for verifiability.
- **Persist vector stores**: Save embeddings to disk to avoid re-computing on every startup.
- **Batch embeddings**: Embed documents in batches of 100 to avoid API timeouts.
- **Hybrid search**: Combine semantic (embedding) search with keyword (BM25) search for better results.
