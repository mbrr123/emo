"""HAMILTON reads the controller's output; it must never import or drive the controller."""

import ast
from pathlib import Path

HAMILTON = Path(__file__).resolve().parents[1] / "src" / "air" / "hamilton"


def test_hamilton_does_not_import_safety():
    bad = []
    for p in HAMILTON.rglob("*.py"):
        for node in ast.walk(ast.parse(p.read_text())):
            mods = []
            if isinstance(node, ast.Import):
                mods = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                mods = [node.module]
            bad += [f"{p.name}: {m}" for m in mods if m.startswith(("air.safety", "air.emote", "air.forecast"))]
    assert not bad


def test_ranker_has_no_io_or_llm_imports():
    src = (HAMILTON / "ranker.py").read_text()
    for mod in ("httpx", "requests", "socket", "threading", "time", "random", "air.hamilton.llm"):
        assert f"import {mod}" not in src and f"from {mod} " not in src


def test_end_to_end_with_controller_on_fake_streams():
    from air.contracts import Mode
    from air.fakes import fake_emote_stream
    from air.hamilton import Hamilton
    from air.safety import SafetyController

    for arc in ("calm", "escalation", "quiet_distress"):
        ctl = SafetyController(call_id=arc, now=0.0)
        h = Hamilton(use_configured_backend=False)
        modes = []
        for s in fake_emote_stream(arc, arc=arc, seconds=90):
            ctl.observe(s, s.t)
            d = ctl.tick(s.t)
            out = h.step(d, s, "payment_discussion")
            assert out.executed in d.mask
            modes.append(d.mode)
        if arc == "calm":
            assert set(modes) == {Mode.NORMAL}
        else:
            assert modes[-1] is Mode.HANDOFF
