"""
Reflection & Replanning Engine.

After every tool call the agent asks: "Am I making progress?"
This module answers that question by:
  1. Detecting repeated action+input fingerprints (loop detection).
  2. Detecting consecutive tool failures (stuck detection).

When either condition is met it returns a reason string and the agent
injects a structured REPLAN message into the conversation, forcing the
LLM to abandon its current strategy.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import List, Tuple


# ── tunables ────────────────────────────────────────────────────────────────
LOOP_WINDOW: int = 4          # number of recent steps to inspect for repeats
LOOP_REPEAT_THRESHOLD: int = 2  # how many identical fingerprints = a loop
MAX_CONSECUTIVE_FAILURES: int = 3  # consecutive FAIL steps before replanning
FINGERPRINT_LEN: int = 120    # chars of action_input used in fingerprint
# ────────────────────────────────────────────────────────────────────────────


@dataclass
class ActionRecord:
    """Immutable record of one tool invocation."""

    action: str
    action_input: str       # JSON string, truncated to FINGERPRINT_LEN chars
    observation: str        # tool output (may be truncated)
    success: bool           # False if observation starts with "Error:"
    iteration: int = 0

    @property
    def fingerprint(self) -> str:
        """Stable key for loop detection: action name + normalised input."""
        return f"{self.action}::{self.action_input[:FINGERPRINT_LEN].strip()}"


@dataclass
class ReplanResult:
    needed: bool
    reason: str
    replan_count_after: int


class ReflectionEngine:
    """Stateful evaluator of agent progress.

    Designed to be called after every tool invocation.  Thread-unsafe by
    design — the agent loop is single-threaded.
    """

    def __init__(self) -> None:
        self.history: List[ActionRecord] = []
        self.replan_count: int = 0

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def record(
        self,
        action: str,
        action_input: str,
        observation: str,
        success: bool,
        iteration: int = 0,
    ) -> None:
        """Append one step to the history."""
        self.history.append(
            ActionRecord(
                action=action,
                action_input=action_input[:FINGERPRINT_LEN],
                observation=observation[:300],
                success=success,
                iteration=iteration,
            )
        )

    def evaluate(self) -> Tuple[bool, str]:
        """Return (should_replan, reason_string).

        Checks two conditions in priority order:
          1. Consecutive failures  — agent is broken / hitting walls
          2. Repeated fingerprints — agent is spinning its wheels
        """
        if not self.history:
            return False, ""

        # ── condition 1: consecutive failures ───────────────────────────
        tail = self.history[-MAX_CONSECUTIVE_FAILURES:]
        if len(tail) == MAX_CONSECUTIVE_FAILURES and all(
            not r.success for r in tail
        ):
            reason = (
                f"{MAX_CONSECUTIVE_FAILURES} consecutive tool failures detected. "
                f"Last error: \"{tail[-1].observation[:120]}\". "
                "Current strategy is not working."
            )
            self.replan_count += 1
            return True, reason

        # ── condition 2: loop / repeated fingerprints ────────────────────
        window = self.history[-LOOP_WINDOW:]
        if len(window) >= LOOP_REPEAT_THRESHOLD:
            counts = Counter(r.fingerprint for r in window)
            top_fp, freq = counts.most_common(1)[0]
            if freq >= LOOP_REPEAT_THRESHOLD:
                action_name = top_fp.split("::")[0]
                reason = (
                    f"Loop detected: action '{action_name}' called {freq}x "
                    f"with identical/near-identical input in the last "
                    f"{len(window)} steps. Circular reasoning."
                )
                self.replan_count += 1
                return True, reason

        return False, ""

    def progress_summary(self) -> str:
        """Human-readable audit trail for injection into the replan message."""
        if not self.history:
            return "No actions recorded yet."
        lines = []
        for r in self.history:
            status = "OK  " if r.success else "FAIL"
            lines.append(
                f"  [{status}] iter={r.iteration:02d}  "
                f"{r.action}({r.action_input[:60]})"
            )
        return "\n".join(lines)

    def recent_failures(self) -> List[str]:
        """Return observation strings for the most recent failed steps."""
        return [
            r.observation for r in self.history if not r.success
        ][-3:]
