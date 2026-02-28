# Skill: Deploy Open-Source Models Locally with Hugging Face

Download, configure, and run open-source LLMs locally using Hugging Face Transformers for agent workloads.

## When to Use
- User wants to run AI models locally instead of using cloud APIs
- User asks about Hugging Face, Transformers, or open-source models
- User needs to deploy Mistral, Llama, Gemma, or other open models
- User wants to reduce API costs by using local inference
- User needs offline or private model deployment

## Instructions

### 1. Installation

```bash
pip install transformers torch accelerate bitsandbytes sentencepiece
```

For GPU support (CUDA):
```bash
pip install torch --index-url https://download.pytorch.org/whl/cu121
```

### 2. Basic Text Generation with Transformers

```python
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
import torch


def load_local_model(model_name: str = "google/gemma-2b-it"):
    """Load a model and tokenizer from Hugging Face."""
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.float16,  # Half precision for GPU memory savings
        device_map="auto",          # Automatically use GPU if available
    )
    return model, tokenizer


def generate_text(model, tokenizer, prompt: str, max_new_tokens: int = 512) -> str:
    """Generate text from a prompt."""
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    outputs = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        temperature=0.7,
        top_p=0.9,
        do_sample=True,
        pad_token_id=tokenizer.eos_token_id,
    )
    # Decode only the generated tokens (not the prompt)
    generated = outputs[0][inputs["input_ids"].shape[1]:]
    return tokenizer.decode(generated, skip_special_tokens=True)


# Usage
model, tokenizer = load_local_model("google/gemma-2b-it")
response = generate_text(model, tokenizer, "Explain what an AI agent is in 3 sentences.")
print(response)
```

### 3. Using Pipelines (Simpler API)

```python
# Text generation pipeline
generator = pipeline(
    "text-generation",
    model="google/gemma-2b-it",
    torch_dtype=torch.float16,
    device_map="auto",
)

result = generator(
    "What is machine learning?",
    max_new_tokens=256,
    temperature=0.7,
    do_sample=True,
)
print(result[0]["generated_text"])
```

### 4. Chat-Format Models (Instruction-Tuned)

```python
def chat_with_local_model(model, tokenizer, messages: list[dict]) -> str:
    """Use chat template for instruction-tuned models."""
    # Apply the model's chat template
    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )

    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    outputs = model.generate(
        **inputs,
        max_new_tokens=512,
        temperature=0.7,
        do_sample=True,
        pad_token_id=tokenizer.eos_token_id,
    )
    generated = outputs[0][inputs["input_ids"].shape[1]:]
    return tokenizer.decode(generated, skip_special_tokens=True)


# Usage with chat format
messages = [
    {"role": "system", "content": "You are a helpful coding assistant."},
    {"role": "user", "content": "Write a Python function to reverse a string."},
]
response = chat_with_local_model(model, tokenizer, messages)
```

### 5. Quantized Models (Lower Memory)

```python
from transformers import BitsAndBytesConfig

# 4-bit quantization — runs larger models on smaller GPUs
quantization_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_quant_type="nf4",
)

model = AutoModelForCausalLM.from_pretrained(
    "mistralai/Mistral-7B-Instruct-v0.3",
    quantization_config=quantization_config,
    device_map="auto",
)

# 8-bit quantization — balanced quality/memory
quantization_config_8bit = BitsAndBytesConfig(load_in_8bit=True)
```

### 6. Hugging Face Inference API (Serverless)

```python
import os
import requests


def hf_inference_api(prompt: str, model: str = "mistralai/Mistral-7B-Instruct-v0.3") -> str:
    """Use Hugging Face's free serverless inference API."""
    api_url = f"https://api-inference.huggingface.co/models/{model}"
    headers = {"Authorization": f"Bearer {os.environ['HF_TOKEN']}"}

    response = requests.post(
        api_url,
        headers=headers,
        json={
            "inputs": prompt,
            "parameters": {
                "max_new_tokens": 512,
                "temperature": 0.7,
                "return_full_text": False,
            },
        },
        timeout=30,
    )
    response.raise_for_status()
    return response.json()[0]["generated_text"]
```

### 7. Local Model as Agent LLM Backend

```python
class LocalLLMClient:
    """LLM client that uses a local Hugging Face model instead of an API."""

    def __init__(self, model_name: str = "google/gemma-2b-it"):
        self.model, self.tokenizer = load_local_model(model_name)
        self.model_name = model_name

    def chat(self, messages: list[dict], temperature: float = 0.7, max_tokens: int = 512, **kwargs) -> dict:
        """Compatible interface with the agent's LLM client."""
        response_text = chat_with_local_model(self.model, self.tokenizer, messages)

        # Estimate token counts
        prompt_text = " ".join(m["content"] for m in messages)
        prompt_tokens = len(self.tokenizer.encode(prompt_text))
        completion_tokens = len(self.tokenizer.encode(response_text))

        return {
            "content": response_text,
            "model": self.model_name,
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
            },
        }


# Use with your agent
from src.agent import Agent, AgentConfig

local_llm = LocalLLMClient("mistralai/Mistral-7B-Instruct-v0.3")
# Swap the agent's LLM client to local
agent = Agent(config=AgentConfig())
agent.llm = local_llm
```

### 8. OpenAI-Compatible Local Server (vLLM / Ollama)

For production local deployment, serve models behind an OpenAI-compatible API:

```bash
# Using Ollama
ollama pull llama3
ollama serve  # Starts on localhost:11434

# Using vLLM
pip install vllm
vllm serve mistralai/Mistral-7B-Instruct-v0.3 --port 8000
```

```python
from openai import OpenAI

# Point OpenAI client at local server
client = OpenAI(
    base_url="http://localhost:11434/v1",  # Ollama
    api_key="not-needed",
)

response = client.chat.completions.create(
    model="llama3",
    messages=[{"role": "user", "content": "Hello!"}],
)
```

### 9. Model Selection Guide

| Model | Parameters | VRAM Needed | Best For |
|-------|-----------|-------------|----------|
| google/gemma-2b-it | 2B | ~4 GB | Quick tasks, low resources |
| google/gemma-7b-it | 7B | ~14 GB | Balanced quality/speed |
| mistralai/Mistral-7B-Instruct | 7B | ~14 GB | Instruction following |
| meta-llama/Llama-3-8B-Instruct | 8B | ~16 GB | General purpose |
| microsoft/Phi-3-mini-4k | 3.8B | ~8 GB | Compact, efficient |

With 4-bit quantization, VRAM requirements drop by ~4x.

### Best Practices

- **Use instruction-tuned models** (names ending in `-it`, `-Instruct`, `-chat`) for agent workloads.
- **Quantize for production**: 4-bit quantization reduces memory 4x with minimal quality loss.
- **`device_map="auto"`**: Automatically distributes model across available GPUs.
- **Chat templates**: Always use `tokenizer.apply_chat_template()` for consistent formatting.
- **Serve with vLLM or Ollama**: For production, serve behind an OpenAI-compatible API rather than loading in-process.
- **Monitor GPU memory**: Use `torch.cuda.memory_summary()` to track VRAM usage.
- **Cache models**: Models download to `~/.cache/huggingface/` — set `HF_HOME` to control location.
