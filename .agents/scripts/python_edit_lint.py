"""Antigravity PostToolUse hook giving instant ruff lint feedback on Python edits.

Runs ``ruff check --output-format=concise`` on edited/written ``.py`` files.
Emits ``{}`` (no-op) when the file is clean; emits ``{"overwriteResult": ...}``
only when lint violations are found so agents fix ``PTH``/``T20``/import issues
immediately instead of waiting for pre-commit.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

_LINT_TOOLS = {"edit_file", "write_file"}


def _find_ruff_bin(file_path: Path) -> str | None:
    for parent in (file_path.parent, *file_path.parents):
        for rel in (".venv/Scripts/ruff.exe", ".venv/bin/ruff"):
            cand = parent / rel
            if cand.exists():
                return str(cand)
        if (parent / "pyproject.toml").exists():
            break
    return shutil.which("ruff")


def _find_project_root(file_path: Path) -> Path:
    for parent in (file_path.parent, *file_path.parents):
        if (parent / "pyproject.toml").exists():
            return parent
    return file_path.parent


def evaluate_hook_payload(payload: dict[str, Any]) -> dict[str, Any]:
    """Run targeted ruff check on modified Python files and surface diagnostics if non-empty."""
    if payload.get("error"):
        return {}

    tool_call = payload.get("toolCall")
    if not isinstance(tool_call, dict) or tool_call.get("name") not in _LINT_TOOLS:
        return {}

    args = tool_call.get("args")
    if not isinstance(args, dict):
        return {}

    raw_path = str(args.get("Path") or "").strip()
    if not raw_path or not raw_path.lower().endswith(".py"):
        return {}

    file_path = Path(raw_path)
    if not file_path.exists():
        return {}

    ruff_bin = _find_ruff_bin(file_path)
    if not ruff_bin:
        return {}

    project_root = _find_project_root(file_path)
    try:
        proc = subprocess.run(
            [ruff_bin, "check", "--output-format=concise", str(file_path)],
            cwd=str(project_root),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=6,
            check=False,
        )
    except Exception:
        return {}

    if proc.returncode == 0:
        return {}

    diagnostics = (proc.stdout or proc.stderr or "").strip()
    if not diagnostics:
        return {}

    try:
        display_path = str(file_path.resolve().relative_to(project_root.resolve()))
    except ValueError:
        display_path = str(file_path)

    clipped = "\n".join(diagnostics.splitlines()[:25])
    return {
        "overwriteResult": (f"Saved {display_path}, but ruff reported lint issue(s):\n{clipped}")
    }


def main() -> int:
    result: dict[str, Any] = {}
    try:
        raw = sys.stdin.read()
        if raw.strip():
            payload = json.loads(raw)
            if isinstance(payload, dict):
                result = evaluate_hook_payload(payload)
    except Exception:
        result = {}
    sys.stdout.write(json.dumps(result) + "\n")
    sys.stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
