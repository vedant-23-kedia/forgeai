"""Minimal chat runner. Works with any agent_definition.json the factory produced.

    python -m forgeai.chat runs/hr_policy/agent_definition.json
    python -m forgeai.chat runs/hr_policy/agent_definition.json --ask "How many days of annual leave do I get?"
"""
import argparse
import json
import sys
from pathlib import Path

from .llm import LLM
from .runtime import Agent


def show(res, verbose=False):
    print(f"\n[{res.status}] {res.answer}")
    for s in res.sources:
        print(f"   source: {s['doc']} - \"{s['quote'][:110]}\"")
    if verbose:
        print("   trace:", json.dumps({k: v for k, v in res.trace.items() if k not in ("retrieved_text", "context_text")}, indent=2)[:900])


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("definition", help="path to agent_definition.json")
    ap.add_argument("--kb", help="knowledge folder (defaults to the one next to the definition)")
    ap.add_argument("--ask", help="ask one question and exit")
    ap.add_argument("--model", help="override the model named in the definition")
    ap.add_argument("-v", "--verbose", action="store_true")
    a = ap.parse_args(argv)

    from .util import read_json
    d = read_json(a.definition)
    llm = LLM(model=a.model or d["model"])
    if not llm.alive():
        sys.exit(f"Ollama is not reachable or model {llm.model} is not pulled.")
    agent = Agent.from_file(a.definition, llm, kb_root=a.kb)
    print(f"{agent.d['name']}  |  model {llm.model}  |  tools: {', '.join(agent.d['tools']) or 'none'}  |  {len(agent.chunks)} chunks")
    if a.ask:
        show(agent.ask(a.ask), a.verbose)
        return
    print("Type a question (blank line or Ctrl+C to quit).")
    history = []
    while True:
        try:
            q = input("\nyou> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not q:
            break
        res = agent.ask(q, history)
        show(res, a.verbose)
        history.append((q, res.answer))


if __name__ == "__main__":
    main()
