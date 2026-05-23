#!/usr/bin/env python3
"""
Resource-Constrained Agentic Planning Loop
==========================================
Entry point.  Runs a single task passed on the command line, or starts
an interactive REPL with --interactive.

Usage
-----
  python main.py "What is the capital of France?"
  python main.py --interactive
  python main.py --model llama3 "Explain black holes"
"""

from __future__ import annotations

import argparse
import json
import sys

from agent.agent import Agent, DEFAULT_MODEL


def _run_single(task: str, model: str) -> None:
    agent = Agent(model=model)
    result = agent.run(task)

    sep = "=" * 64
    print(f"\n{sep}")
    print("FINAL ANSWER")
    print(sep)
    print(result.answer)
    print(sep)
    print(
        json.dumps(
            {
                "stopped_reason": result.stopped_reason,
                "calls_used": result.calls_used,
                "total_cost_usd": round(result.total_cost, 6),
                "replans_triggered": result.replans_triggered,
            },
            indent=2,
        )
    )


def _interactive(model: str) -> None:
    print(
        "Resource-Constrained Agent — Interactive Mode\n"
        f"Model: {model}   Budget: 10 calls / $0.20 per task\n"
        "Type 'quit' or 'exit' to stop.\n"
    )
    while True:
        try:
            task = input("Task> ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nBye.")
            break

        if not task:
            continue
        if task.lower() in ("quit", "exit", "q"):
            print("Bye.")
            break

        _run_single(task, model)
        print()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Resource-Constrained Agentic Planning Loop (Ollama / Mistral)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            '  python main.py "What is the Pythagorean theorem?"\n'
            "  python main.py --interactive\n"
            "  python main.py --model llama3 "
            '"Write Python code to reverse a string"\n'
        ),
    )
    parser.add_argument(
        "task",
        nargs="?",
        help="Task for the agent to solve",
    )
    parser.add_argument(
        "--interactive", "-i",
        action="store_true",
        help="Start interactive REPL (one fresh agent per task)",
    )
    parser.add_argument(
        "--model", "-m",
        default=DEFAULT_MODEL,
        help=f"Ollama model name (default: {DEFAULT_MODEL})",
    )

    args = parser.parse_args()

    if args.interactive:
        _interactive(args.model)
    elif args.task:
        _run_single(args.task, args.model)
    else:
        parser.print_help()
        sys.exit(1)


if __name__ == "__main__":
    main()
