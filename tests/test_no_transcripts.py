"""Guard the core promise: no speech recognition, no words, anywhere in the package."""

import ast
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src" / "air"
BANNED = {
    "whisper", "faster_whisper", "speech_recognition", "vosk", "deepspeech", "nemo",
    "pocketsphinx", "assemblyai", "deepgram",
}


def _imports(path: Path) -> set[str]:
    tree = ast.parse(path.read_text())
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            names.add(node.module.split(".")[0])
    return names


def test_no_asr_imports():
    offenders = {
        str(p.relative_to(SRC)): sorted(_imports(p) & BANNED) for p in SRC.rglob("*.py")
    }
    assert not {k: v for k, v in offenders.items() if v}
