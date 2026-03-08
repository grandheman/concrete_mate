# OpenRouter LLM Model Research: Expertise by Task

> Research conducted March 2026. Prices from OpenRouter's live catalog.
> Purpose: Identify which models to delegate specific tasks to for maximum cost efficiency.

## Guiding Principle

**Don't use a cheaper model just to save money. Use it because it's genuinely good at the specific task.** Claude Code (Opus/Sonnet) remains the orchestrator and handles complex, context-heavy work. We only delegate when a cheaper model matches or exceeds Claude's quality for a narrow task type.

---

## Task-to-Model Mapping

### 1. Classification & Simple Extraction

**Why delegate:** Classification is a well-bounded task. Small models handle it nearly as well as frontier models. This is where the biggest cost savings exist.

| Model | OpenRouter ID | Input $/M | Output $/M | Notes |
|-------|--------------|-----------|------------|-------|
| Liquid LFM-2 24B | `liquid/lfm-2-24b-a2b` | $0.03 | $0.12 | Cheapest paid model on OpenRouter |
| Gemma-3n-E4B | `google/gemma-3n-e4b-it` | $0.02 | $0.04 | Google's ultra-lightweight |
| GLM-4.7 Flash | `z-ai/glm-4.7-flash` | $0.06 | $0.40 | 30B, fast inference |
| Llama 3.3 70B | `meta-llama/llama-3.3-70b-instruct:free` | FREE | FREE | GPT-4 level, rate-limited |

**Verdict:** For high-volume classification, `liquid/lfm-2-24b-a2b` at $0.03/M input is 166x cheaper than Claude Opus ($5/M). Quality is sufficient for sentiment, category, and label tasks.

---

### 2. Summarization & Long-Context Analysis

**Why delegate:** Summarization is a strength of many models. Gemini and Qwen offer 1M context windows at a fraction of Claude's cost, and their summarization quality is competitive.

| Model | OpenRouter ID | Input $/M | Output $/M | Context | Notes |
|-------|--------------|-----------|------------|---------|-------|
| Qwen 3.5 Flash | `qwen/qwen3.5-flash-02-23` | $0.10 | $0.40 | 1M | Best value for long docs |
| Gemini 3.1 Flash Lite | `google/gemini-3.1-flash-lite-preview` | $0.25 | $1.50 | 1M | 90% discount on cached tokens |
| Gemini 2.0 Flash Exp | `google/gemini-2.0-flash-exp:free` | FREE | FREE | 1M | Rate-limited but free |
| Gemini 3 Flash | `google/gemini-3-flash` | $0.50 | $3.00 | 1M | Reliable, multimodal |

**Verdict:** `qwen/qwen3.5-flash-02-23` at $0.10/M with 1M context is 50x cheaper than Claude Opus and excels at summarization. For zero-cost, Gemini 2.0 Flash Exp is excellent with rate limits.

---

### 3. Code Generation (Boilerplate & Standard Patterns)

**Why delegate:** For standard boilerplate, scaffolding, and well-known patterns, specialized coding models perform well. Complex architecture and debugging should stay on Claude.

| Model | OpenRouter ID | Input $/M | Output $/M | Notes |
|-------|--------------|-----------|------------|-------|
| MiMo-V2-Flash | `xiaomi/mimo-v2-flash` | $0.09 | $0.29 | #1 open-source SWE-bench |
| Qwen3-Coder-Next | `qwen/qwen3-coder-next` | $0.12 | $0.75 | 80B MoE, built for coding agents |
| DeepSeek V3.2 | `deepseek/deepseek-v3.2` | $0.25 | $0.40 | ~90% of GPT-5 quality |
| Devstral 2 | `mistralai/devstral-2:free` | FREE | FREE | 123B, agentic coding features |
| MiniMax M2.1 | `minimax/minimax-m2.1` | $0.27 | $0.95 | Lightweight coding agent |

**Verdict:** `xiaomi/mimo-v2-flash` at $0.09/M is the best coding value — #1 on SWE-bench among open-source models. For free, Devstral 2 is a strong coding specialist.

**Keep on Claude:** Complex refactoring, architectural decisions, multi-file reasoning across unfamiliar codebases.

---

### 4. Reasoning & Math

**Why delegate selectively:** Deep reasoning is where frontier models shine. However, DeepSeek R1 matches OpenAI o1-level reasoning at dramatically lower cost, and some tasks don't need frontier-tier reasoning.

| Model | OpenRouter ID | Input $/M | Output $/M | Notes |
|-------|--------------|-----------|------------|-------|
| OLMo-3 32B Think | `allenai/olmo-3-32b-think` | $0.15 | $0.50 | Strong reasoning, Apache 2.0 |
| DeepSeek R1 | `deepseek/deepseek-r1:free` | FREE | FREE | o1-level reasoning, rate-limited |
| DeepSeek R1 (paid) | `deepseek/deepseek-r1` | $0.55 | $2.19 | Same quality, no rate limits |
| Inception Mercury-2 | `inception/mercury-2` | $0.25 | $0.75 | 1000+ tok/sec, reasoning diffusion |

**Verdict:** `deepseek/deepseek-r1` (free or $0.55/M paid) is the clear winner for delegated reasoning tasks. It matches o1-level performance at a fraction of the cost.

**Keep on Claude:** Multi-step reasoning that requires full codebase context, architectural trade-off analysis.

---

### 5. Quick Formatting & Mechanical Transforms

**Why delegate:** Renaming, reformatting, converting between formats — these are mechanical tasks where any competent model works fine.

| Model | OpenRouter ID | Input $/M | Output $/M | Notes |
|-------|--------------|-----------|------------|-------|
| GPT-5 nano | `openai/gpt-5-nano` | $0.05 | $0.40 | OpenAI's cheapest |
| Mistral Small 3.1 | `mistralai/mistral-small-3.1:free` | FREE | FREE | Fast, reliable |
| Llama 3.1 8B | `meta-llama/llama-3.1-8b-instruct` | $0.02 | $0.05 | Ultra-cheap |

**Verdict:** `meta-llama/llama-3.1-8b-instruct` at $0.02/M is 250x cheaper than Claude Opus for mechanical transforms. Quality is more than sufficient.

---

### 6. Creative Writing & Prose

**Why generally NOT delegate:** Claude is widely regarded as having "the most soul" for creative writing. The quality gap here is real and noticeable.

| Model | OpenRouter ID | Input $/M | Output $/M | Notes |
|-------|--------------|-----------|------------|-------|
| MiniMax M2-Her | `minimax/minimax-m2-her` | $0.30 | $1.20 | Dialogue/character specialist |
| DeepSeek V3.2 | `deepseek/deepseek-v3.2` | $0.25 | $0.40 | Serviceable for drafts |

**Verdict:** Keep creative writing on Claude unless generating rough drafts that will be heavily edited.

---

## Cost Comparison Summary

| Task | Best Cheap Model | Cost (In/Out per M) | vs Claude Opus ($5/$25) | Quality Gap |
|------|-----------------|---------------------|------------------------|-------------|
| Classification | Liquid LFM-2 | $0.03/$0.12 | **166x cheaper** | Negligible |
| Summarization | Qwen 3.5 Flash | $0.10/$0.40 | **50x cheaper** | Minimal |
| Boilerplate code | MiMo-V2-Flash | $0.09/$0.29 | **55x cheaper** | Small |
| Reasoning | DeepSeek R1 | FREE or $0.55/$2.19 | **9-∞x cheaper** | Minimal |
| Formatting | Llama 3.1 8B | $0.02/$0.05 | **250x cheaper** | Negligible |
| Creative writing | Keep on Claude | — | — | Significant |
| Complex coding | Keep on Claude | — | — | Significant |
| Architecture | Keep on Claude | — | — | Significant |

---

## Free Models Worth Using (OpenRouter)

All free models have rate limits (typically 20 req/min, 200 req/day).

| Model | OpenRouter ID | Context | Best For |
|-------|--------------|---------|----------|
| DeepSeek R1 0528 | `deepseek/deepseek-r1:free` | 164K | Reasoning, math |
| Devstral 2 | `mistralai/devstral-2:free` | 262K | Coding, multi-file edits |
| Llama 3.3 70B | `meta-llama/llama-3.3-70b-instruct:free` | 131K | General tasks, classification |
| Gemini 2.0 Flash Exp | `google/gemini-2.0-flash-exp:free` | 1M | Long docs, summarization |
| Qwen3-Coder | `qwen/qwen3-coder:free` | 262K | Code generation |
| Mistral Small 3.1 | `mistralai/mistral-small-3.1:free` | 128K | Quick simple tasks |
| MiMo-V2-Flash | `xiaomi/mimo-v2-flash:free` | 262K | SWE-bench leader coding |

---

## Recommended Escalation Pattern

For maximum cost efficiency, route tasks through this escalation chain:

```
Level 0 (FREE):     Llama 3.3 70B / DeepSeek R1 / Gemini 2.0 Flash
Level 1 ($0.02-0.10): Llama 3.1 8B / MiMo-V2-Flash / Qwen 3.5 Flash
Level 2 ($0.25-0.55): DeepSeek V3.2 / DeepSeek R1 (paid) / Gemini Flash
Level 3 ($3-5):      Claude Sonnet / Claude Opus (orchestrator)
```

Only escalate when the cheaper model's output quality is insufficient for the task.

---

## OpenRouter API Quick Reference

- **Endpoint:** `https://openrouter.ai/api/v1/chat/completions`
- **Auth:** `Authorization: Bearer $OPENROUTER_API_KEY`
- **Compatible with:** OpenAI SDK (change baseURL)
- **Model list:** `GET https://openrouter.ai/api/v1/models`
- **Free model suffix:** Append `:free` to compatible model IDs
- **No markup:** OpenRouter charges exactly what the provider charges

---

## Sources

- [OpenRouter Models](https://openrouter.ai/models)
- [OpenRouter Pricing](https://openrouter.ai/pricing)
- [PricePerToken.com](https://pricepertoken.com/)
- [TeamDay: Best Free Models on OpenRouter (Feb 2026)](https://www.teamday.ai/blog/best-free-ai-models-openrouter-2026)
- [TeamDay: Top AI Models on OpenRouter (Feb 2026)](https://www.teamday.ai/blog/top-ai-models-openrouter-2026)
- [DEV.to: Choosing an LLM in 2026](https://dev.to/superorange0707/choosing-an-llm-in-2026-the-practical-comparison-table-specs-cost-latency-compatibility-354g)
- [CostGoat OpenRouter Calculator (Mar 2026)](https://costgoat.com/pricing/openrouter)
- [Artificial Analysis LLM Leaderboard](https://artificialanalysis.ai/leaderboards/models)
- [LLM Stats Benchmarks](https://llm-stats.com/benchmarks)
- [VERTU: Open Source LLM Leaderboard 2026](https://vertu.com/lifestyle/open-source-llm-leaderboard-2026-rankings-benchmarks-the-best-models-right-now/)
- [Onyx: Best LLM for Coding 2026](https://onyx.app/best-llm-for-coding)
- [Claude Code Skills Documentation](https://code.claude.com/docs/en/skills)
