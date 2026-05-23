"""
ReAct Agent — Reasoning + Acting planning loop.

Architecture:
  1. Build system prompt (injecting live budget state every iteration).
  2. Call Ollama/Mistral, charge budget.
  3. Parse Thought / Action / Action Input  OR  Final Answer.
  4. Run the named tool; record observation.
  5. Pass observation to ReflectionEngine; if replanning needed, inject
     a structured REPLAN message into the conversation.
  6. Repeat until Final Answer, budget exhausted, or max iterations.

BudgetExceeded is never caught inside the loop — it propagates to run()
which surfaces a clean partial-result report and exits immediately.
"""

from __future__ import annotations

import json
import os
import re
from typing import Any, Dict, List, Optional, Tuple

import ollama

from .budget import BudgetEnforcer, BudgetExceeded
from .reflection import ReflectionEngine
from .tools.web_search import WebSearchTool
from .tools.code_executor import CodeExecutorTool
from .tools.knowledge_lookup import KnowledgeLookupTool

# ── defaults ─────────────────────────────────────────────────────────────────
DEFAULT_MODEL: str = os.getenv("OLLAMA_MODEL", "mistral")
OLLAMA_HOST: str = os.getenv("OLLAMA_HOST", "http://localhost:11434")
MAX_ITERATIONS: int = 20          # safety net; budget is the primary stopper
OBSERVATION_TRUNCATE: int = 2_000  # chars; keeps context window sane


# ── prompt templates ──────────────────────────────────────────────────────────

_SYSTEM_TEMPLATE = """\
You are an autonomous AI agent that solves tasks step by step using tools.

━━━━━━━━━━━━━━━━━━━━━━  HARD BUDGET (READ FIRST)  ━━━━━━━━━━━━━━━━━━━━━━━━
Max LLM calls : {max_calls}   |   Remaining: {calls_left}
Max cost       : ${max_cost:.2f}   |   Remaining: ${budget_left:.4f}
{budget_warning}
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

AVAILABLE TOOLS
───────────────
{tools_desc}

RESPONSE FORMAT  (strictly follow — no deviations)
────────────────
When you need a tool:

    Thought: <your step-by-step reasoning>
    Action: <exact tool name>
    Action Input: <single valid JSON object with the required keys>

When you have the final answer:

    Thought: <brief reasoning>
    Final Answer: <complete, self-contained answer to the task>

RULES
─────
• Emit EXACTLY ONE action or one Final Answer per response — never both.
• Action Input must be a single JSON object, e.g. {{"query": "example"}}.
• If a tool returns an error, try a DIFFERENT approach — never retry the same call.
• If budget is CRITICAL (≤2 calls left), give your best partial Final Answer NOW.
• Be concise and efficient. Aim to solve tasks in 3-5 steps.
"""

_BUDGET_WARNING_CRITICAL = (
    "⚠  CRITICAL: ≤2 calls remaining. Give Final Answer with what you have NOW."
)
_BUDGET_WARNING_LOW = (
    "⚡ LOW BUDGET: Consolidate findings and aim for Final Answer soon."
)

_REPLAN_TEMPLATE = """\
━━━━━━━━━━━━━━━━━━━━━━  REPLANNING REQUIRED  ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Your current strategy is NOT working. Reason:
  {reason}

What you have tried so far:
{progress}

INSTRUCTIONS:
  1. Do NOT repeat any action listed above.
  2. Pick a completely different tool or approach.
  3. If you cannot make progress, give your best partial Final Answer now.

Remaining budget: {calls_left} calls | ${budget_left:.4f}
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"""

_FORMAT_ERROR_MSG = (
    "Your response did not follow the required format.\n"
    "Respond with EXACTLY:\n\n"
    "    Thought: <reasoning>\n"
    "    Action: <tool_name>\n"
    "    Action Input: {\"key\": \"value\"}\n\n"
    "OR:\n\n"
    "    Thought: <reasoning>\n"
    "    Final Answer: <answer>\n\n"
    "Do NOT include markdown code blocks or any other text."
)


# ── result dataclass ──────────────────────────────────────────────────────────

class AgentResult:
    """Return value of Agent.run()."""

    def __init__(
        self,
        task: str,
        answer: str,
        stopped_reason: str,
        calls_used: int,
        total_cost: float,
        replans_triggered: int,
        completed_steps: List[str],
    ) -> None:
        self.task = task
        self.answer = answer
        self.stopped_reason = stopped_reason
        self.calls_used = calls_used
        self.total_cost = total_cost
        self.replans_triggered = replans_triggered
        self.completed_steps = completed_steps

    def to_dict(self) -> dict:
        return {
            "task": self.task,
            "answer": self.answer,
            "stopped_reason": self.stopped_reason,
            "calls_used": self.calls_used,
            "total_cost_usd": round(self.total_cost, 6),
            "replans_triggered": self.replans_triggered,
            "completed_steps": self.completed_steps,
        }


# ── agent ─────────────────────────────────────────────────────────────────────

class Agent:
    """Resource-constrained ReAct agent backed by Ollama."""

    def __init__(self, model: str = DEFAULT_MODEL) -> None:
        self.model = model
        self.client = ollama.Client(host=OLLAMA_HOST)
        self.budget = BudgetEnforcer()
        self.reflection = ReflectionEngine()
        self.tools: Dict[str, Any] = {
            "web_search": WebSearchTool(),
            "code_executor": CodeExecutorTool(),
            "knowledge_lookup": KnowledgeLookupTool(),
        }

    # ------------------------------------------------------------------
    # Prompt helpers
    # ------------------------------------------------------------------

    def _tools_desc(self) -> str:
        lines = []
        for tool in self.tools.values():
            schema = ", ".join(
                f'"{k}": {v}' for k, v in tool.input_schema.items()
            )
            lines.append(
                f"• {tool.name}\n"
                f"    {tool.description}\n"
                f"    Input: {{{schema}}}"
            )
        return "\n\n".join(lines)

    def _system_prompt(self) -> str:
        if self.budget.is_critical:
            warning = _BUDGET_WARNING_CRITICAL
        elif self.budget.calls_remaining <= 4:
            warning = _BUDGET_WARNING_LOW
        else:
            warning = ""

        return _SYSTEM_TEMPLATE.format(
            max_calls=self.budget.MAX_CALLS,
            max_cost=self.budget.MAX_COST,
            calls_left=self.budget.calls_remaining,
            budget_left=self.budget.budget_remaining,
            budget_warning=warning,
            tools_desc=self._tools_desc(),
        )

    # ------------------------------------------------------------------
    # LLM call
    # ------------------------------------------------------------------

    def _call_llm(
        self, messages: List[dict], label: str = "step"
    ) -> str:
        """Gate through budget, call Ollama, return content string."""
        self.budget.pre_check()          # raises BudgetExceeded if at limit

        try:
            response = self.client.chat(
                model=self.model,
                messages=messages,
                options={
                    "temperature": 0.1,
                    "num_predict": 1024,
                },
            )
        except Exception as exc:
            # Connection errors, model not found, etc.
            raise RuntimeError(
                f"Ollama error ({self.model} @ {OLLAMA_HOST}): {exc}\n"
                "Is Ollama running?  Try: ollama serve"
            ) from exc

        # Token counts — Ollama returns these as top-level fields
        try:
            prompt_tokens: int = response.prompt_eval_count or 0
            completion_tokens: int = response.eval_count or 0
            content: str = response.message.content
        except AttributeError:
            # Older ollama-python versions return a plain dict
            prompt_tokens = response.get("prompt_eval_count", 0) or 0
            completion_tokens = response.get("eval_count", 0) or 0
            content = response["message"]["content"]

        # Fallback estimation when Ollama omits counts (cached prompt)
        if prompt_tokens == 0:
            total_input_chars = sum(len(m.get("content", "")) for m in messages)
            prompt_tokens = max(1, total_input_chars // 4)
        if completion_tokens == 0:
            completion_tokens = max(1, len(content) // 4)

        cost = self.budget.charge(prompt_tokens, completion_tokens, label)

        print(
            f"  [Budget] #{self.budget.calls:02d}/{self.budget.MAX_CALLS}  "
            f"tok={prompt_tokens}+{completion_tokens}  "
            f"cost=${cost:.4f}  total=${self.budget.total_cost:.4f}"
        )
        return content

    # ------------------------------------------------------------------
    # Parsing
    # ------------------------------------------------------------------

    @staticmethod
    def _parse(text: str) -> dict:
        """Extract Thought, Action, Action Input, or Final Answer.

        Returns a dict with keys: thought, action, action_input, final_answer.
        Handles slightly malformed JSON by extracting the innermost {...}.
        """
        result: dict = {
            "thought": "",
            "action": None,
            "action_input": None,
            "final_answer": None,
        }

        # Thought (greedy — stops at next keyword)
        m = re.search(
            r"Thought:\s*(.+?)(?=Action:|Final Answer:|$)",
            text,
            re.DOTALL | re.IGNORECASE,
        )
        if m:
            result["thought"] = m.group(1).strip()

        # Final Answer (takes priority over action)
        fa = re.search(
            r"Final Answer:\s*(.+)",
            text,
            re.DOTALL | re.IGNORECASE,
        )
        if fa:
            result["final_answer"] = fa.group(1).strip()
            return result

        # Action name
        am = re.search(r"Action:\s*(\w+)", text, re.IGNORECASE)
        if am:
            result["action"] = am.group(1).strip().lower()

        # Action Input — find outermost JSON object
        aim = re.search(
            r"Action Input:\s*(\{.*\})",
            text,
            re.DOTALL | re.IGNORECASE,
        )
        if aim:
            raw_json = aim.group(1)
            try:
                result["action_input"] = json.loads(raw_json)
            except json.JSONDecodeError:
                # Try innermost valid JSON fragment
                for match in re.finditer(r"\{[^{}]+\}", raw_json):
                    try:
                        result["action_input"] = json.loads(match.group(0))
                        break
                    except json.JSONDecodeError:
                        continue
                if result["action_input"] is None:
                    result["action_input"] = {"raw_input": raw_json.strip()}

        return result

    # ------------------------------------------------------------------
    # Tool dispatch
    # ------------------------------------------------------------------

    def _run_tool(
        self, name: str, inputs: dict
    ) -> Tuple[str, bool]:
        """Dispatch to the named tool.  Returns (observation, success)."""
        if name not in self.tools:
            return (
                f"Error: Unknown tool '{name}'. "
                f"Valid tools: {list(self.tools.keys())}",
                False,
            )
        try:
            obs: str = self.tools[name].run(**inputs)
            success = not obs.lower().startswith("error:")
            return obs, success
        except TypeError as exc:
            return (
                f"Error: Wrong arguments for '{name}': {exc}. "
                f"Expected schema: {self.tools[name].input_schema}",
                False,
            )

    # ------------------------------------------------------------------
    # Main loop
    # ------------------------------------------------------------------

    def run(self, task: str) -> AgentResult:
        """Execute the ReAct loop for the given task.

        Returns an AgentResult regardless of how execution ended
        (success, budget exhausted, max iterations, or runtime error).
        """
        sep = "=" * 64
        print(f"\n{sep}\nTASK: {task}\n{sep}")

        messages: List[dict] = [
            {"role": "system", "content": self._system_prompt()},
            {"role": "user", "content": f"Task: {task}"},
        ]

        final_answer: Optional[str] = None
        stopped_reason: str = "completed"
        format_error_streak: int = 0
        MAX_FORMAT_ERRORS: int = 3

        try:
            for iteration in range(1, MAX_ITERATIONS + 1):
                print(f"\n{'─' * 40}")
                print(f"ITERATION {iteration}")

                # ── inject replan message if reflection says so ──────────
                should_replan, reason = self.reflection.evaluate()
                if should_replan:
                    print(f"  [REPLAN] {reason}")
                    replan_msg = _REPLAN_TEMPLATE.format(
                        reason=reason,
                        progress=self.reflection.progress_summary(),
                        calls_left=self.budget.calls_remaining,
                        budget_left=self.budget.budget_remaining,
                    )
                    messages.append({"role": "user", "content": replan_msg})

                # ── refresh system prompt with current budget state ──────
                messages[0]["content"] = self._system_prompt()

                # ── LLM call ─────────────────────────────────────────────
                raw = self._call_llm(messages, label=f"iter_{iteration:02d}")

                print(f"  [LLM]\n{raw[:600]}{'…' if len(raw) > 600 else ''}")

                parsed = self._parse(raw)
                thought = parsed["thought"]
                if thought:
                    print(f"  [Thought] {thought[:200]}")

                # ── Final Answer ─────────────────────────────────────────
                if parsed["final_answer"]:
                    final_answer = parsed["final_answer"]
                    self.budget.record_step("Final answer produced")
                    stopped_reason = "completed"
                    break

                # ── malformed response ───────────────────────────────────
                if not parsed["action"]:
                    format_error_streak += 1
                    print(
                        f"  [WARN] No action found in response "
                        f"(streak={format_error_streak})"
                    )
                    messages.append({"role": "assistant", "content": raw})
                    messages.append(
                        {"role": "user", "content": _FORMAT_ERROR_MSG}
                    )
                    if format_error_streak >= MAX_FORMAT_ERRORS:
                        stopped_reason = "format_error"
                        final_answer = (
                            "Agent could not produce a valid response format "
                            "after multiple attempts. Partial work:\n"
                            + self.budget.summary()
                        )
                        break
                    continue

                format_error_streak = 0  # reset on valid action

                # ── tool execution ───────────────────────────────────────
                tool_name = parsed["action"]
                tool_input = parsed["action_input"] or {}
                print(
                    f"  [Action] {tool_name}("
                    f"{json.dumps(tool_input)[:120]})"
                )

                observation, success = self._run_tool(tool_name, tool_input)
                obs_display = observation[:OBSERVATION_TRUNCATE]
                print(
                    f"  [Observation] {'OK' if success else 'FAIL'}: "
                    f"{obs_display[:200]}"
                )

                # Record for reflection engine
                self.reflection.record(
                    action=tool_name,
                    action_input=json.dumps(tool_input),
                    observation=observation,
                    success=success,
                    iteration=iteration,
                )
                self.budget.record_step(
                    f"{tool_name}: {'success' if success else 'failed'} "
                    f"({obs_display[:60]})"
                )

                # Append assistant + user observation to conversation
                messages.append({"role": "assistant", "content": raw})
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            f"Observation: {obs_display}\n\n"
                            "Continue. Use the observation above to make progress "
                            "toward the final answer."
                        ),
                    }
                )

            else:
                stopped_reason = "max_iterations"
                final_answer = (
                    f"Reached maximum iteration limit ({MAX_ITERATIONS}) "
                    "without producing a Final Answer.\n\n"
                    + self.budget.summary()
                )

        except BudgetExceeded as exc:
            stopped_reason = "budget_exceeded"
            final_answer = (
                f"BUDGET LIMIT REACHED — execution stopped immediately.\n"
                f"Reason: {exc}\n\n"
                f"Partial completion report:\n{self.budget.summary()}"
            )
            print(f"\n  *** BUDGET EXCEEDED: {exc} ***")

        print(f"\n{self.budget.summary()}")

        return AgentResult(
            task=task,
            answer=final_answer or "No answer produced.",
            stopped_reason=stopped_reason,
            calls_used=self.budget.calls,
            total_cost=self.budget.total_cost,
            replans_triggered=self.reflection.replan_count,
            completed_steps=self.budget.completed_steps,
        )
