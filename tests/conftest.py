import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


class FakeLLM:
    """Stands in for the Ollama client. `handler(prompt_text, schema)` returns the dict to hand back."""

    model = "fake"

    def __init__(self, handler):
        self.handler = handler
        self.budget = None
        self.calls = []
        self.stats = {"calls": 0, "cached": 0, "prompt_tokens": 0, "completion_tokens": 0, "seconds": 0.0}
        self.by_tag = {}

    def json(self, messages, schema, **kw):
        text = "\n".join(m["content"] for m in messages)
        self.calls.append(text)
        return self.handler(text, schema)

    def alive(self):
        return True
