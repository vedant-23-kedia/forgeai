"""Thin Ollama client.

Three things in here that matter for the rest of the project:
  * every call goes through one place, so tokens and seconds get counted for the budget
  * responses are cached on disk (temperature 0 + fixed seed), which makes re-runs cheap
  * json calls use ollama's schema-constrained output, then still validate and retry
"""
import hashlib
import json
import os
import re
import time
from pathlib import Path

import requests

DEFAULT_MODEL = os.environ.get("FORGE_MODEL", "qwen2.5:3b")
DEFAULT_HOST = os.environ.get("OLLAMA_HOST_URL", "http://localhost:11434")


class LLMError(RuntimeError):
    pass


class BudgetExceeded(RuntimeError):
    pass


class Budget:
    """Token + wall-clock cap for one factory run."""

    def __init__(self, max_tokens: int = 0, max_seconds: float = 0):
        self.max_tokens = max_tokens      # 0 means unlimited
        self.max_seconds = max_seconds
        self.tokens = 0
        self.started = time.time()

    @property
    def elapsed(self) -> float:
        return time.time() - self.started

    def add(self, n: int):
        self.tokens += n

    def exceeded(self) -> bool:
        if self.max_tokens and self.tokens >= self.max_tokens:
            return True
        if self.max_seconds and self.elapsed >= self.max_seconds:
            return True
        return False

    def remaining_fraction(self) -> float:
        fr = [1.0]
        if self.max_tokens:
            fr.append(1 - self.tokens / self.max_tokens)
        if self.max_seconds:
            fr.append(1 - self.elapsed / self.max_seconds)
        return max(0.0, min(fr))

    def summary(self) -> dict:
        return {"tokens": self.tokens, "seconds": round(self.elapsed, 1),
                "max_tokens": self.max_tokens, "max_seconds": self.max_seconds}


class LLM:
    def __init__(self, model: str = DEFAULT_MODEL, host: str = DEFAULT_HOST, cache_dir=None,
                 num_ctx: int = 4096, budget: Budget = None, seed: int = 7):
        self.model = model
        self.host = host.rstrip("/")
        self.num_ctx = num_ctx
        self.seed = seed
        self.budget = budget
        self.cache_dir = Path(cache_dir) if cache_dir else None
        if self.cache_dir:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.stats = {"calls": 0, "cached": 0, "prompt_tokens": 0, "completion_tokens": 0, "seconds": 0.0}
        self.by_tag = {}

    # ----- low level -----
    def _key(self, messages, schema, temperature, seed, max_tokens):
        blob = json.dumps([self.model, self.num_ctx, messages, schema, temperature, seed, max_tokens],
                          sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()

    def chat(self, messages, schema=None, temperature=0.0, seed=None, max_tokens=700, tag="misc") -> str:
        seed = self.seed if seed is None else seed
        if self.budget and self.budget.exceeded():
            raise BudgetExceeded("run budget used up")
        key = self._key(messages, schema, temperature, seed, max_tokens)
        cpath = self.cache_dir / f"{key}.json" if self.cache_dir else None
        if cpath and cpath.exists():
            hit = json.loads(cpath.read_text(encoding="utf-8"))
            self._count(tag, hit["pt"], hit["ct"], 0.0, cached=True)
            return hit["text"]

        payload = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "keep_alive": "30m",
            "options": {"temperature": temperature, "seed": seed, "num_ctx": self.num_ctx,
                        "num_predict": max_tokens},
        }
        if schema:
            payload["format"] = schema
        t0 = time.time()
        try:
            r = requests.post(f"{self.host}/api/chat", json=payload, timeout=600)
            r.raise_for_status()
        except requests.RequestException as e:
            raise LLMError(f"ollama call failed ({e}). Is `ollama serve` running and is {self.model} pulled?") from e
        data = r.json()
        text = data.get("message", {}).get("content", "")
        pt, ct = data.get("prompt_eval_count", 0), data.get("eval_count", 0)
        self._count(tag, pt, ct, time.time() - t0)
        if cpath:
            cpath.write_text(json.dumps({"text": text, "pt": pt, "ct": ct}), encoding="utf-8")
        return text

    def _count(self, tag, pt, ct, secs, cached=False):
        s = self.stats
        s["calls"] += 1
        s["cached"] += int(cached)
        s["prompt_tokens"] += pt
        s["completion_tokens"] += ct
        s["seconds"] += secs
        t = self.by_tag.setdefault(tag, {"calls": 0, "tokens": 0, "seconds": 0.0})
        t["calls"] += 1
        t["tokens"] += pt + ct
        t["seconds"] += secs
        if self.budget:
            self.budget.add(pt + ct)

    # ----- json helper -----
    def json(self, messages, schema, temperature=0.0, max_tokens=700, tag="misc", retries=2) -> dict:
        last = None
        for attempt in range(retries + 1):
            seed = self.seed + attempt  # a different seed on retry, otherwise we'd get the same garbage
            text = self.chat(messages, schema=schema, temperature=temperature if attempt == 0 else 0.3,
                             seed=seed, max_tokens=max_tokens, tag=tag)
            obj = parse_json(text)
            if obj is not None and _fits(obj, schema):
                return obj
            last = text
        raise LLMError(f"model did not return valid json for tag={tag}: {last[:200]!r}")

    def alive(self) -> bool:
        try:
            r = requests.get(f"{self.host}/api/tags", timeout=5)
            names = [m["name"] for m in r.json().get("models", [])]
            return any(n == self.model or n.split(":")[0] == self.model for n in names)
        except Exception:
            return False


def parse_json(text: str):
    if not text:
        return None
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    m = re.search(r"\{.*\}", text, re.S)
    if m:
        try:
            return json.loads(m.group(0))
        except json.JSONDecodeError:
            return None
    return None


def _fits(obj, schema) -> bool:
    """Cheap check: required keys exist. The model is already schema-constrained, this is a seatbelt."""
    if not isinstance(obj, dict):
        return False
    for k in schema.get("required", []):
        if k not in obj:
            return False
    return True
