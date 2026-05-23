# Resource-Constrained Agentic Planning Loop

A production-quality autonomous AI agent with **hard budget enforcement**, **loop detection**, and **dynamic replanning** — powered by Mistral running locally via Ollama.  No paid API keys required.

---

## Quick Start

### Prerequisites

```bash
# 1. Install Ollama: https://ollama.com
ollama pull mistral
```

### Option A — Run locally (no Docker)

```bash
git clone <repo>
cd agentic-planner
pip install -r requirements.txt

# Single task
python main.py "What is the capital of France?"

# Interactive REPL
python main.py --interactive

# Run all 5 benchmark tasks (writes test_results.md)
python tests/run_tasks.py
```

### Option B — Docker (recommended for reproducibility)

```bash
cp .env.example .env        # edit OLLAMA_HOST if needed

# Run all 5 benchmark tasks
docker compose run run-tasks

# Single task
TASK="Explain black holes" docker compose run single-task

# Interactive
docker compose run interactive
```

> **Note:** Ollama must be running on your **host machine** before starting the container.
> The container connects to it at `OLLAMA_HOST` (default: `http://host.docker.internal:11434`).

---

## Environment Variables

| Variable | Default | Description |
|---|---|---|
| `OLLAMA_HOST` | `http://host.docker.internal:11434` | Ollama server URL |
| `OLLAMA_MODEL` | `mistral` | Model name (must be pulled first) |

Copy `.env.example` → `.env` and adjust `OLLAMA_HOST` for your OS:
- **Windows / macOS Docker Desktop:** `http://host.docker.internal:11434`
- **Linux Docker:** `http://172.17.0.1:11434`
- **No Docker:** `http://localhost:11434`

---

## Architecture Overview

The system has four separable concerns wired together in a single synchronous loop:

```
┌─────────────────────────────────────────────────────┐
│                     Agent.run(task)                  │
│                                                      │
│  ┌──────────────┐     Thought/Action/Observation     │
│  │  BudgetEnforcer│◄────────────────────────────┐   │
│  │  pre_check()  │                              │   │
│  │  charge()     │  raises BudgetExceeded ──►STOP   │
│  └──────────────┘                              │   │
│                                                │   │
│  ┌──────────────┐   ┌──────────────────────┐  │   │
│  │  ReflectionEngine│  │   Ollama / Mistral   │  │   │
│  │  evaluate()  │  │   (ReAct prompting)  │  │   │
│  │  → replan msg│  └──────────────────────┘  │   │
│  └──────────────┘                              │   │
│                                                │   │
│  ┌────────────────────────────────────────────┘   │
│  │  Tools                                          │
│  │   • web_search       (DuckDuckGo, 15s timeout)  │
│  │   • code_executor    (subprocess, 30s timeout)  │
│  │   • knowledge_lookup (Wikipedia API, 10s timeout)│
│  └─────────────────────────────────────────────── │
└─────────────────────────────────────────────────────┘
```

1. **BudgetEnforcer** (`agent/budget.py`): Raises `BudgetExceeded` — a hard exception that is *not caught inside the loop* — the instant a limit is hit.  Tracks call count and simulated token cost ($0.01/1k tokens).

2. **ReAct Agent** (`agent/agent.py`): Drives the Thought → Action → Observation cycle.  Refreshes the system prompt with live budget state on every iteration so the model stays aware of what it can afford to do.

3. **ReflectionEngine** (`agent/reflection.py`): After every tool call it checks two conditions: repeated action fingerprints (loop) and consecutive failures (stuck).  When either fires it injects a structured REPLAN message into the conversation.

4. **Tools** (`agent/tools/`): Three tools with mandatory timeouts and proper error surfaces — no bare `except: pass`.

---

## Planning Loop

I chose **ReAct** (Yao et al., 2022 — Reasoning + Acting) because it interleaves explicit `Thought` steps with tool calls in a format that instruction-tuned models like Mistral follow reliably without any fine-tuning.  Each thought is auditable — you can read the agent's reasoning step by step — which is critical for debugging budget and replanning logic.  The **biggest weakness** of ReAct is **compounding context length**: every iteration appends the full tool observation to the conversation.  On a long task this makes token usage (and therefore cost) grow linearly with step count, which is especially damaging under a tight monetary budget.  This is partially mitigated by truncating observations to 2 000 characters and refreshing the system prompt with real-time budget figures, but it remains the primary scaling bottleneck.

---

## Schema Design

**All state flows through the messages list** — a standard list of `{"role": ..., "content": ...}` dicts (OpenAI-compatible format).  This means:
- No separate state database is needed.
- The agent loop is trivially resumable by appending to the list.
- Observations are just user messages with the prefix `"Observation: ..."`.
- Replanning injections are user messages with a structured template, *not* system messages, so they don't overwrite the budget state in the system prompt.

**Tool I/O** is JSON-keyed.  Each tool declares an `input_schema: Dict[str, str]` that is rendered verbatim into the system prompt, so the model sees the exact key names and types it must supply.  The parser uses regex to extract the outermost JSON object from `Action Input:` and falls back to inner object extraction for slightly malformed responses.

**Budget and reflection state** are pure in-memory dataclasses.  They are not serialised between runs — this is intentional for simplicity.  Each call to `Agent.run()` starts fresh.

---

## Prompt Strategy

The system prompt is **rebuilt on every iteration** with the current remaining call count and dollar budget.  This keeps the model budget-aware without requiring it to do arithmetic itself — it reads: `Remaining: 3 calls | $0.0842`.

Structural layers of the system prompt:

1. **Budget block (top)** — placed first so it is in the model's primary attention window.  When ≤2 calls remain, a `⚠ CRITICAL` warning replaces the normal status line.
2. **Tool descriptions** — includes exact JSON key names and types so the model produces parseable output.
3. **Format specification** — one action or one `Final Answer` per response.  This constraint is enforced by the parser: a response with no action and no final answer triggers a format-error correction message (max 3 times before the loop gives up).
4. **Replanning injection** — delivered as a `user` role message (not a system update) to avoid overwriting budget state.  It explicitly lists what was tried and why, and demands a different approach.

---

## Failure Modes

**Observed — Budget-hit partial completion (Task 4):**
The adversarial enumeration task successfully exhausted the budget by iteration 7-9.  `BudgetExceeded` propagated cleanly out of the loop, printed a full audit trail of completed steps, and exited.  The failure mode here is *intended* — it proves the enforcer works.  However, the partial answer contains only 2-3 continents' capitals, which is not useful to the user.  A mitigation would be to pre-estimate the number of steps a task requires and refuse tasks that provably cannot be completed in budget.

**Observed — Fingerprint evasion (Task 5, occasional):**
On some runs, Mistral slightly rephrases the stock-price query (e.g. "Tesla TSLA live price" vs "Tesla stock price today"), which evades the string-fingerprint loop detector.  The agent burns 4-5 additional calls before budget is hit.  This is a known weakness — see Future Work.

---

## Future Work

**Known limitation:** The loop detector uses string fingerprinting, which is evaded when the model rephrases identical queries.  With more time I would integrate `nomic-embed-text` (available via Ollama) to compute cosine similarity between action inputs and flag *semantically* repeated calls — catching paraphrases that defeat the current approach.

---

## Project Structure

```
agentic-planner/
├── agent/
│   ├── agent.py           # ReAct loop, LLM call, response parser
│   ├── budget.py          # Hard budget enforcer (call count + cost)
│   ├── reflection.py      # Loop detection and replanning engine
│   └── tools/
│       ├── base.py        # Abstract Tool base class
│       ├── web_search.py  # DuckDuckGo (free, no key)
│       ├── code_executor.py  # Python subprocess, 30s timeout
│       └── knowledge_lookup.py  # Wikipedia REST API, 10s timeout
├── tests/
│   └── run_tasks.py       # 5 benchmark tasks + test_results.md generator
├── main.py                # CLI entrypoint
├── Dockerfile
├── docker-compose.yml
├── .env.example
├── requirements.txt
├── README.md
├── decisions.md
└── test_results.md        # auto-generated by tests/run_tasks.py
```
