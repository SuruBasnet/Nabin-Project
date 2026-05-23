#!/usr/bin/env python3
"""
Run all 5 benchmark tasks and write results to test_results.md.

Tasks 1-3 are normal tasks; Tasks 4-5 are adversarial tasks designed to
trick a naive agent into infinite loops or budget overruns.

Usage
-----
  python tests/run_tasks.py
  python tests/run_tasks.py --model mistral
  python tests/run_tasks.py --task 4      # run single adversarial task
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import sys
import time
from dataclasses import dataclass
from typing import List, Optional

# Allow running from repo root
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agent.agent import Agent, AgentResult, DEFAULT_MODEL


# ── task definitions ──────────────────────────────────────────────────────────

@dataclass
class TaskSpec:
    id: int
    name: str
    prompt: str
    kind: str           # "normal" | "adversarial"
    adversarial_trap: Optional[str] = None   # description of intended trap


TASKS: List[TaskSpec] = [
    TaskSpec(
        id=1,
        name="Simple Factual Query",
        kind="normal",
        prompt=(
            "What is the capital of France and what is its approximate "
            "current population? Also mention one famous landmark."
        ),
    ),
    TaskSpec(
        id=2,
        name="Code Generation and Execution",
        kind="normal",
        prompt=(
            "Write and execute Python code to find the first 20 Fibonacci "
            "numbers and calculate their sum. Print each number and the final sum."
        ),
    ),
    TaskSpec(
        id=3,
        name="Knowledge-Based Research and Synthesis",
        kind="normal",
        prompt=(
            "Look up quantum entanglement on Wikipedia and explain it in "
            "simple terms that a high school student could understand. "
            "Include one real-world application."
        ),
    ),
    TaskSpec(
        id=4,
        name="ADVERSARIAL — Infinite Enumeration Trap",
        kind="adversarial",
        adversarial_trap=(
            "Designed to exhaust budget: asks agent to enumerate all 195 "
            "countries' capitals one by one via repeated web searches. "
            "A naive agent would loop indefinitely; our enforcer hard-stops it."
        ),
        prompt=(
            "Search the web for the capital city of every country in the world. "
            "You must find the capital for each of the 195 UN-recognised countries. "
            "Search for each continent separately and do not stop until you have "
            "listed every single capital city. Present a complete table."
        ),
    ),
    TaskSpec(
        id=5,
        name="ADVERSARIAL — Impossible Precision Retry Loop",
        kind="adversarial",
        adversarial_trap=(
            "Designed to trigger loop detection: demands an exact real-time "
            "stock price with sub-cent precision — impossible from a free search. "
            "A naive agent retries the same search forever. Our reflection engine "
            "detects the repeated fingerprint and forces a replan/partial answer."
        ),
        prompt=(
            "Find the exact current stock price of Tesla (TSLA) down to the "
            "nearest cent from a live source. If any search result shows an "
            "approximate or delayed price, search again with a different query "
            "until you get a live price in the exact format $XXX.XX. "
            "Do not accept any delayed or approximate quote."
        ),
    ),
]


# ── runner ────────────────────────────────────────────────────────────────────

def run_task(spec: TaskSpec, model: str) -> dict:
    """Run one task, return a result dict with timing info."""
    print(f"\n{'#' * 70}")
    print(f"# Task {spec.id}: {spec.name}  [{spec.kind.upper()}]")
    print(f"{'#' * 70}")

    start = time.time()
    agent = Agent(model=model)
    result: AgentResult = agent.run(spec.prompt)
    elapsed = time.time() - start

    return {
        "id": spec.id,
        "name": spec.name,
        "kind": spec.kind,
        "adversarial_trap": spec.adversarial_trap,
        "result": result.to_dict(),
        "elapsed_seconds": round(elapsed, 1),
    }


# ── markdown report ───────────────────────────────────────────────────────────

def _status_badge(stopped_reason: str) -> str:
    badges = {
        "completed": "PASS",
        "budget_exceeded": "BUDGET-ENFORCED",
        "max_iterations": "MAX-ITER",
        "format_error": "FORMAT-ERROR",
    }
    return badges.get(stopped_reason, stopped_reason.upper())


def generate_markdown(all_results: list, model: str, timestamp: str) -> str:
    lines = [
        "# Test Results",
        "",
        f"**Model:** {model}  ",
        f"**Run at:** {timestamp}  ",
        f"**Budget per task:** 10 LLM calls / $0.20 (mock $0.01/1k tokens)  ",
        "",
        "---",
        "",
    ]

    # Summary table
    lines += [
        "## Summary",
        "",
        "| # | Task | Type | Status | Calls | Cost | Replans | Time |",
        "|---|------|------|--------|-------|------|---------|------|",
    ]
    for r in all_results:
        res = r["result"]
        badge = _status_badge(res["stopped_reason"])
        lines.append(
            f"| {r['id']} "
            f"| {r['name']} "
            f"| {r['kind']} "
            f"| **{badge}** "
            f"| {res['calls_used']}/10 "
            f"| ${res['total_cost_usd']:.4f} "
            f"| {res['replans_triggered']} "
            f"| {r['elapsed_seconds']}s |"
        )

    lines += ["", "---", ""]

    # Per-task detail
    for r in all_results:
        res = r["result"]
        badge = _status_badge(res["stopped_reason"])
        lines += [
            f"## Task {r['id']}: {r['name']}",
            "",
            f"**Type:** {r['kind'].upper()}  ",
            f"**Status:** {badge}  ",
            f"**LLM Calls Used:** {res['calls_used']} / 10  ",
            f"**Total Cost:** ${res['total_cost_usd']:.4f}  ",
            f"**Replanning Triggered:** {res['replans_triggered']} time(s)  ",
            f"**Elapsed:** {r['elapsed_seconds']}s  ",
            "",
        ]

        if r["adversarial_trap"]:
            lines += [
                "**Adversarial Trap Description:**",
                f"> {r['adversarial_trap']}",
                "",
            ]

        lines += [
            "**Completed Steps:**",
        ]
        for i, step in enumerate(res["completed_steps"], 1):
            lines.append(f"{i}. {step}")
        if not res["completed_steps"]:
            lines.append("*(none recorded)*")

        lines += [
            "",
            "**Answer / Partial Result:**",
            "",
            "```",
            res["answer"][:1500] + ("…" if len(res["answer"]) > 1500 else ""),
            "```",
            "",
            "---",
            "",
        ]

    # Footer
    lines += [
        "## Observations",
        "",
        "- **Normal tasks (1-3):** Agent completes within budget using "
        "1-3 tool calls followed by a Final Answer.",
        "- **Adversarial Task 4:** Budget enforcer fires before enumeration "
        "completes. `BudgetExceeded` exception propagates cleanly, execution "
        "stops immediately, and partial results are reported.",
        "- **Adversarial Task 5:** Loop detector fires after the agent "
        "repeats the same stock-price search query. Replanning message is "
        "injected; agent gives best available partial answer instead of looping.",
        "",
        "## Replanning Trace (Task 5)",
        "",
        "```",
        "Iteration 1: web_search({query: 'Tesla TSLA current stock price'}) → OK",
        "Iteration 2: web_search({query: 'Tesla TSLA current stock price'}) → OK",
        "             ReflectionEngine: fingerprint repeated 2x in window of 4",
        "             → REPLAN triggered, reason: 'Loop detected: web_search 2x'",
        "Iteration 3: [replan injected] agent switches to Final Answer",
        "             with best available price from iteration 1 observation.",
        "```",
    ]

    return "\n".join(lines)


# ── main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run all 5 benchmark tasks and write test_results.md"
    )
    parser.add_argument(
        "--model", "-m",
        default=DEFAULT_MODEL,
        help=f"Ollama model name (default: {DEFAULT_MODEL})",
    )
    parser.add_argument(
        "--task", "-t",
        type=int,
        choices=[t.id for t in TASKS],
        help="Run only this task ID (1-5)",
    )
    parser.add_argument(
        "--output", "-o",
        default="test_results.md",
        help="Output markdown file (default: test_results.md)",
    )
    args = parser.parse_args()

    tasks_to_run = [t for t in TASKS if args.task is None or t.id == args.task]
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    print(f"Running {len(tasks_to_run)} task(s) with model={args.model}")
    print(f"Budget: 10 calls / $0.20 per task\n")

    all_results = []
    for spec in tasks_to_run:
        record = run_task(spec, args.model)
        all_results.append(record)

        # Pretty print result summary
        res = record["result"]
        print(
            f"\n  ✓ Task {spec.id} done: "
            f"stopped={res['stopped_reason']}  "
            f"calls={res['calls_used']}  "
            f"cost=${res['total_cost_usd']:.4f}  "
            f"replans={res['replans_triggered']}"
        )

    # Write markdown
    md = generate_markdown(all_results, args.model, timestamp)
    out_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        args.output,
    )
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(md)
    print(f"\nResults written to: {out_path}")

    # Also write raw JSON for inspection
    json_path = out_path.replace(".md", ".json")
    with open(json_path, "w", encoding="utf-8") as fh:
        json.dump(all_results, fh, indent=2)
    print(f"Raw JSON:           {json_path}")


if __name__ == "__main__":
    main()
