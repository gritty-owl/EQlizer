"""Static AST Guard: enforces ZERO ASR, text-tokenizer, LLM, or cloud imports in runtime/."""
from __future__ import annotations

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNTIME_DIR = ROOT / "runtime"

FORBIDDEN_ROOT_MODULES: frozenset[str] = frozenset(
    {
        "whisper",
        "faster_whisper",
        "openai",
        "anthropic",
        "google",
        "genai",
        "speech_recognition",
        "vosk",
        "deepspeech",
        "transformers",
        "tokenizers",
        "nltk",
        "spacy",
        "requests",
        "httpx",
        "aiohttp",
        "urllib3",
        "torch",
        "socket",
        "subprocess",
        "http",
        "urllib",
    }
)


def test_runtime_has_zero_asr_or_network_imports() -> None:
    py_files = sorted(RUNTIME_DIR.rglob("*.py"))
    assert py_files, "Expected Python modules in runtime/"

    violations: list[str] = []
    for path in py_files:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root_mod = alias.name.split(".")[0].lower()
                    if root_mod in FORBIDDEN_ROOT_MODULES:
                        violations.append(f"{path.name}:L{node.lineno} imports {alias.name}")
            elif isinstance(node, ast.ImportFrom) and node.module:
                root_mod = node.module.split(".")[0].lower()
                if root_mod in FORBIDDEN_ROOT_MODULES:
                    violations.append(f"{path.name}:L{node.lineno} imports from {node.module}")
            elif isinstance(node, ast.Call):
                fn = node.func
                is_import_mod = (
                    (isinstance(fn, ast.Attribute) and fn.attr == "import_module")
                    or (isinstance(fn, ast.Name) and fn.id == "__import__")
                )
                if is_import_mod and node.args:
                    arg0 = node.args[0]
                    if isinstance(arg0, ast.Constant) and isinstance(arg0.value, str):
                        root_mod = arg0.value.split(".")[0].lower()
                        if root_mod in FORBIDDEN_ROOT_MODULES:
                            violations.append(f"{path.name}:L{node.lineno} dynamic import of {arg0.value}")

    assert not violations, "Forbidden ASR/LLM/network imports in runtime/:\n" + "\n".join(violations)


def test_audit_schema_has_no_transcript_or_audio_fields() -> None:
    """Ensure schemas.py and audit_store.py never declare transcript or raw audio columns."""
    for fname in ("schemas.py", "audit_store.py"):
        p = RUNTIME_DIR / fname
        if not p.exists():
            continue
        text = p.read_text(encoding="utf-8").lower()
        for bad_col in ("transcript_text", "asr_text", "raw_audio_blob", "wav_bytes"):
            assert bad_col not in text, f"Forbidden privacy field {bad_col!r} found in {fname}"
