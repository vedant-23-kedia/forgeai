"""The tool registry the factory picks from.

Four tools. Each one has a `needs` hint that the selector shows to the model, and a precondition
(csv_lookup is useless without a csv in the folder, so it can never be attached then).
"""
import ast
import datetime as dt
import operator
import re

import requests

from .util import norm, tokens

# ------------------------------------------------------------------ calculator

_OPS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
    ast.Pow: operator.pow, ast.Mod: operator.mod, ast.FloorDiv: operator.floordiv,
    ast.USub: operator.neg, ast.UAdd: operator.pos,
}


def _eval(node):
    if isinstance(node, ast.Expression):
        return _eval(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        a, b = _eval(node.left), _eval(node.right)
        if isinstance(node.op, ast.Pow) and abs(b) > 12:
            raise ValueError("exponent too large")
        return _OPS[type(node.op)](a, b)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval(node.operand))
    raise ValueError("only plain arithmetic is allowed")


def calculator(expression: str = "", **_) -> dict:
    expr = str(expression).replace(",", "").replace("x", "*").replace("×", "*").replace("^", "**")
    expr = re.sub(r"[$€£]", "", expr)
    expr = re.sub(r"(\d+(?:\.\d+)?)\s*%\s*of\s*", r"(\1/100)*", expr)
    try:
        val = _eval(ast.parse(expr.strip(), mode="eval"))
    except ZeroDivisionError:
        return {"error": "division by zero"}
    except (ValueError, SyntaxError, TypeError) as e:
        return {"error": f"could not evaluate '{expression}': {e}"}
    if isinstance(val, float):
        val = round(val, 6)
    return {"expression": expression, "result": val}


# ------------------------------------------------------------------ current date

def current_date(**_) -> dict:
    now = dt.datetime.now()
    return {"date": now.date().isoformat(), "weekday": now.strftime("%A"), "time": now.strftime("%H:%M")}


# ------------------------------------------------------------------ weather (open-meteo, no key)

def weather_lookup(city: str = "", **_) -> dict:
    if not city:
        return {"error": "no city given"}
    try:
        g = requests.get("https://geocoding-api.open-meteo.com/v1/search",
                         params={"name": city, "count": 1}, timeout=10).json()
        if not g.get("results"):
            return {"error": f"city '{city}' not found"}
        loc = g["results"][0]
        w = requests.get("https://api.open-meteo.com/v1/forecast", params={
            "latitude": loc["latitude"], "longitude": loc["longitude"],
            "current": "temperature_2m,wind_speed_10m,precipitation,wind_gusts_10m",
            "wind_speed_unit": "kn", "timezone": "auto"}, timeout=10).json()
        cur = w.get("current", {})
        return {"city": loc["name"], "country": loc.get("country", ""), "time": cur.get("time"),
                "temperature_c": cur.get("temperature_2m"), "wind_speed_knots": cur.get("wind_speed_10m"),
                "wind_gusts_knots": cur.get("wind_gusts_10m"), "precipitation_mm": cur.get("precipitation")}
    except (requests.RequestException, ValueError, KeyError) as e:
        return {"error": f"weather service unavailable: {e}"}


# ------------------------------------------------------------------ csv lookup

def csv_lookup(rows: list = None, query: str = "", limit: int = 5, **_) -> dict:
    """rows come from the agent runtime (it holds the csv files from the knowledge base)."""
    rows = rows or []
    q = tokens(query)
    if not q:
        return {"error": "empty query"}
    scored = []
    for r in rows:
        row_text = set(tokens(" ".join(str(v) for v in r.values())))
        hit = sum(1 for t in q if t in row_text)
        if hit:
            scored.append((hit / len(q), r))
    scored.sort(key=lambda x: -x[0])
    best = [r for s, r in scored[:limit] if s >= 0.5]
    return {"query": query, "matches": best, "count": len(best)}


# ------------------------------------------------------------------ registry

REGISTRY = {
    "csv_lookup": {
        "fn": csv_lookup,
        "description": "Look up exact rows (part numbers, prices, stock, lead times...) in a csv table from the knowledge base.",
        "needs": "look up specific records in a catalogue or spreadsheet table (for example part availability, prices, stock levels, lead times of listed items).",
        "args": {"query": "words to match against the table rows, e.g. a part name or number"},
        "requires_csv": True,
    },
    "calculator": {
        "fn": calculator,
        "description": "Evaluate an arithmetic expression exactly (totals, unit prices times quantity, percentages).",
        "needs": "calculate numbers (for example work out order totals, costs, discounts, freight charges, percentages or unit conversions).",
        "args": {"expression": "a plain arithmetic expression such as 12 * 45.5"},
        "requires_csv": False,
    },
    "weather_lookup": {
        "fn": weather_lookup,
        "description": "Get the current weather (temperature, wind in knots, precipitation) for a city from the open-meteo public API.",
        "needs": "report the current weather, wind, temperature or rain conditions at a place.",
        "args": {"city": "name of a city or port"},
        "requires_csv": False,
    },
    "current_date": {
        "fn": current_date,
        "description": "Return today's date and weekday.",
        "needs": "know today's date, because the answer depends on it (for example 'if they order today', 'by today', 'how many days until', 'has it expired', or giving a delivery or arrival date counted from today).",
        "args": {},
        "requires_csv": False,
    },
}


def run_tool(name: str, args: dict, csv_rows: list = None) -> dict:
    spec = REGISTRY.get(name)
    if not spec:
        return {"error": f"unknown tool '{name}'"}
    args = dict(args or {})
    if name == "csv_lookup":
        args["rows"] = csv_rows or []
    try:
        return spec["fn"](**args)
    except TypeError as e:
        return {"error": f"bad arguments for {name}: {e}"}
    except Exception as e:  # tools must never take the agent down
        return {"error": f"{name} failed: {e}"}


def tool_brief(names: list) -> str:
    lines = []
    for n in names:
        s = REGISTRY[n]
        a = ", ".join(f'"{k}": <{v}>' for k, v in s["args"].items()) or "no arguments"
        lines.append(f"- {n}({a}): {s['description']}")
    return "\n".join(lines)
