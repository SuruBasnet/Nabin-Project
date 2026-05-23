# Engineering Decisions

This file documents specific trade-offs made during development.

---

## Decision 1 — Budget Enforcement Strategy

**I considered** printing a warning message and setting a `stopped` flag when the budget was hit, but **chose** raising a dedicated `BudgetExceeded` exception that is intentionally *not caught* inside the agent loop **because** a flag-based approach allows the loop to complete its current iteration before checking — meaning one extra (over-budget) LLM call could still be made.  A raised exception halts execution at the exact line where the limit is hit, guaranteeing zero overspend.  The exception propagates to `Agent.run()`, which catches it, reports partial results, and exits — giving a clean boundary between "enforcement" and "reporting" without any swallowed errors.

---

## Decision 2 — Loop Detection via String Fingerprinting

**I considered** using embedding-based semantic similarity (e.g. `nomic-embed-text` via Ollama) to detect repeated actions, but **chose** string fingerprinting (action name + first 120 chars of JSON input) **because** it requires zero additional model calls or dependencies, making it free from a budget perspective.  Every embedding comparison would cost a call to a second model, which would eat into the 10-call budget reserved for actual task-solving.  The trade-off is that the fingerprint detector is evaded by rephrased queries — a known limitation documented in the README — but for the majority of naive-loop patterns (identical retries) it works correctly with no budget overhead.

---

## Decision 3 — Wikipedia as the Custom Tool

**I considered** building a general URL-fetcher / HTML scraper as the third tool (enabling the agent to read any webpage), but **chose** the Wikipedia REST API **because** a general scraper introduces substantial complexity: HTML parsing, JavaScript rendering, rate limits, robots.txt compliance, and wildly variable output quality.  The Wikipedia REST API returns a clean, pre-extracted `extract` field in JSON with no parsing required, a generous rate limit, and no authentication.  This makes it a reliable source of authoritative factual knowledge that complements web search (which returns opinionated snippets) without adding engineering risk or external dependencies.

---

## Decision 4 — Threading for Tool Timeouts (not SIGALRM)

**I considered** using Python's `signal.SIGALRM` to enforce per-tool timeouts, but **chose** daemon-thread + `thread.join(timeout=N)` **because** `SIGALRM` is only available on Unix and the project must run on Windows (where Ollama is commonly used).  The threading approach is cross-platform: the daemon thread is started, we wait at most `N` seconds, and if the thread is still alive after the join we return an `Error:` observation and let the agent replan.  The daemon flag ensures the thread is killed when the main process exits, preventing zombie threads from blocking shutdown.

---

## Decision 5 — Replanning via User-Role Message Injection

**I considered** updating the system prompt to trigger replanning (e.g. appending the replan instruction to the system message), but **chose** injecting a separate `user`-role message **because** the system prompt is rebuilt on every iteration with fresh budget figures.  If replan content were merged into the system prompt, the budget-refresh logic would have to preserve and merge it — adding state management complexity.  A user-role injection is append-only: it slots naturally into the conversation history, the model treats it as authoritative instruction, and the system prompt stays a clean, stateless template that only the `_system_prompt()` method owns.
