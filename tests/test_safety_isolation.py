"""The controller must not depend on HAMILTON, any LLM client, or the network."""

import ast
from pathlib import Path

SAFETY = Path(__file__).resolve().parents[1] / "src" / "air" / "safety"
FORBIDDEN_PREFIXES = (
    "air.hamilton", "air.emote", "air.forecast", "air.dashboard",
    "ollama", "openai", "llama_cpp", "transformers", "torch", "httpx", "requests", "anthropic",
    "socket", "asyncio", "subprocess",
)


def test_safety_imports_are_allowlisted():
    bad = []
    for p in SAFETY.rglob("*.py"):
        for node in ast.walk(ast.parse(p.read_text())):
            mods = []
            if isinstance(node, ast.Import):
                mods = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                mods = [node.module]
            bad += [f"{p.name}: {m}" for m in mods if m.startswith(FORBIDDEN_PREFIXES)]
    assert not bad
