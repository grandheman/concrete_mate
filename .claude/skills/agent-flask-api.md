# Skill: Serve an AI Agent via Flask

Create a Flask web application that exposes an AI agent as a REST API with HTML rendering support.

## When to Use
- User wants a simple web API for an agent using Flask
- User prefers Flask over FastAPI for its simplicity
- User needs server-side HTML rendering with agent responses
- User wants a lightweight micro-framework for agent serving

## Instructions

Flask is a micro-framework ideal for simple web routing and HTML rendering. Use it when you need a lightweight agent API without FastAPI's async features.

### 1. Installation

```bash
pip install flask openai python-dotenv
```

### 2. Basic Flask Agent API

```python
import os
import uuid
from collections import defaultdict

from dotenv import load_dotenv
from flask import Flask, request, jsonify, render_template_string
from openai import OpenAI

load_dotenv()

app = Flask(__name__)
client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
sessions: dict[str, list[dict]] = defaultdict(list)

SYSTEM_PROMPT = "You are a helpful AI assistant. Be concise and accurate."


@app.route("/health")
def health():
    return jsonify({"status": "healthy", "version": "0.1.0"})


@app.route("/api/chat", methods=["POST"])
def chat():
    data = request.get_json()
    if not data or "message" not in data:
        return jsonify({"error": "Missing 'message' field"}), 400

    message = data["message"]
    session_id = data.get("session_id", str(uuid.uuid4()))
    model = data.get("model", "gpt-4o")

    # Add to session history
    sessions[session_id].append({"role": "user", "content": message})

    # Call LLM
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        *sessions[session_id],
    ]

    try:
        response = client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=0.7,
        )
        reply = response.choices[0].message.content
        sessions[session_id].append({"role": "assistant", "content": reply})

        return jsonify({
            "response": reply,
            "session_id": session_id,
            "model": model,
            "usage": {
                "prompt_tokens": response.usage.prompt_tokens,
                "completion_tokens": response.usage.completion_tokens,
            },
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/sessions/<session_id>", methods=["DELETE"])
def clear_session(session_id):
    sessions.pop(session_id, None)
    return jsonify({"status": "cleared", "session_id": session_id})
```

### 3. HTML Chat Interface

```python
CHAT_HTML = """
<!DOCTYPE html>
<html>
<head>
    <title>AI Agent Chat</title>
    <style>
        body { font-family: sans-serif; max-width: 700px; margin: 40px auto; padding: 0 20px; }
        #messages { border: 1px solid #ddd; padding: 20px; height: 400px; overflow-y: auto; margin-bottom: 10px; }
        .user { color: #0066cc; margin: 8px 0; }
        .assistant { color: #333; margin: 8px 0; }
        #input-area { display: flex; gap: 8px; }
        #user-input { flex: 1; padding: 8px; font-size: 14px; }
        button { padding: 8px 20px; cursor: pointer; }
    </style>
</head>
<body>
    <h1>AI Agent Chat</h1>
    <div id="messages"></div>
    <div id="input-area">
        <input type="text" id="user-input" placeholder="Type a message..." onkeypress="if(event.key==='Enter')sendMessage()">
        <button onclick="sendMessage()">Send</button>
    </div>
    <script>
        let sessionId = null;
        async function sendMessage() {
            const input = document.getElementById('user-input');
            const msg = input.value.trim();
            if (!msg) return;
            input.value = '';
            addMessage('user', msg);
            const resp = await fetch('/api/chat', {
                method: 'POST',
                headers: {'Content-Type': 'application/json'},
                body: JSON.stringify({message: msg, session_id: sessionId})
            });
            const data = await resp.json();
            if (data.error) { addMessage('assistant', 'Error: ' + data.error); return; }
            sessionId = data.session_id;
            addMessage('assistant', data.response);
        }
        function addMessage(role, text) {
            const div = document.getElementById('messages');
            div.innerHTML += '<p class="' + role + '"><b>' + role + ':</b> ' + text + '</p>';
            div.scrollTop = div.scrollHeight;
        }
    </script>
</body>
</html>
"""


@app.route("/")
def index():
    return render_template_string(CHAT_HTML)
```

### 4. Running the Server

```bash
# Development
flask --app app run --debug --port 5000

# Production with gunicorn
pip install gunicorn
gunicorn app:app --bind 0.0.0.0:5000 --workers 4
```

### 5. Testing with curl

```bash
# Chat
curl -X POST http://localhost:5000/api/chat \
  -H "Content-Type: application/json" \
  -d '{"message": "What is Python?", "model": "gpt-4o"}'

# Health check
curl http://localhost:5000/health
```

### 6. Dependencies

```toml
[project]
dependencies = [
    "flask>=3.0",
    "openai>=1.0",
    "python-dotenv>=1.0",
    "gunicorn>=22.0",
]
```

### Flask vs. FastAPI

| Feature | Flask | FastAPI |
|---------|-------|---------|
| Learning curve | Lower | Moderate |
| Async support | Limited (requires extensions) | Native |
| Auto-docs | No (needs Flask-RESTX) | Built-in (Swagger UI) |
| Validation | Manual | Automatic (Pydantic) |
| Performance | Good | Better (async I/O) |
| HTML rendering | Built-in (Jinja2) | Requires setup |
| Best for | Simple APIs, web apps | High-performance APIs |

### Best Practices

- **Use Flask for simplicity**: When you need a quick API or server-rendered UI without async complexity.
- **Validate inputs manually**: Flask doesn't auto-validate — always check `request.get_json()`.
- **Use Gunicorn in production**: Flask's development server is single-threaded and not production-ready.
- **Session cleanup**: Implement session expiry to prevent unbounded memory growth.
- **Error handlers**: Register `@app.errorhandler(404)` and `@app.errorhandler(500)` for clean error responses.
