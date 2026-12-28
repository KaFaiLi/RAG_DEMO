"""Antigravity PreToolUse hook enforcing git & data hygiene guardrails.

1. Hard-blocks (``decision: "deny"``) ``git add`` / ``git commit`` commands
   targeting secrets or runtime data (``.env``, ``data/qdrant_storage``,
   ``*.db*``, ``data/processed/``, raw corpus binaries other than ``manifest.json``).
2. Prompts (``decision: "ask"``) when ``git commit`` is executed directly on
   branch ``main`` while staged files touch ``src/``, ``scripts/``, or ``tests/``,
   nudging agents to use an isolated worktree per ``AGENTS.md``.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

_GIT_ADD_OR_COMMIT_RE = re.compile(r"\bgit\b[^\r\n;|&]*\b(add|commit)\b", re.IGNORECASE)
_GIT_COMMIT_RE = re.compile(r"\bgit\b[^\r\n;|&]*\bcommit\b", re.IGNORECASE)
_CD_DIR_RE = re.compile(
    r"(?:Push-Location|Set-Location|cd|git\s+-C)\s+['\"]?([^'\"\r\n;|]+?)['\"]?(?=\s*(?:;|\||$|\s+-))"
    r"|(?:Push-Location|Set-Location|cd)\s+['\"]?([^'\"\r\n;|]+)['\"]?",
    re.IGNORECASE,
)

_FORBIDDEN_PATH_RE = re.compile(
    r"(?:^|[\s'\"/\\])("
    r"\.env(?:\.local)?(?=$|[\s'\"])"
    r"|data[/\\]qdrant_storage(?:[/\\][^\s'\"]*)?"
    r"|data[/\\]processed(?:[/\\][^\s'\"]*)?"
    r"|data[/\\]eval[/\\]reports(?:[/\\][^\s'\"]*)?"
    r"|data[/\\]eval[/\\]bad_cases\.jsonl"
    r"|[^\s'\"]+\.db(?:-wal|-shm)?(?=$|[\s'\"])"
    r")",
    re.IGNORECASE,
)
_RAW_BINARY_RE = re.compile(
    r"(?:^|[\s'\"])data[/\\]raw[/\\](?!manifest\.json(?:$|[\s'\"]))[^\s'\"]+",
    re.IGNORECASE,
)
_CODE_PREFIXES = ("src/", "scripts/", "tests/")


def _resolve_target_dir(cmd_line: str, base_cwd: str) -> Path:
    cwd_path = Path(base_cwd) if base_cwd else Path.cwd()
    target = cwd_path
    for match in _CD_DIR_RE.finditer(cmd_line):
        raw_dir = (match.group(1) or match.group(2) or "").strip()
        if not raw_dir:
            continue
        candidate = Path(raw_dir)
        if not candidate.is_absolute():
            candidate = (cwd_path / candidate).resolve()
        if candidate.exists():
            target = candidate
    return target


def _git_output(repo_dir: Path, git_args: list[str]) -> str:
    try:
        return subprocess.check_output(
            ["git", "-C", str(repo_dir), *git_args],
            stderr=subprocess.DEVNULL,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=3,
        ).strip()
    except Exception:
        return ""


def _is_forbidden_staged_path(rel_path: str) -> bool:
    norm = rel_path.replace("\\", "/").lstrip("./")
    lower = norm.lower()
    if lower in {".env", ".env.local", "data/eval/bad_cases.jsonl"}:
        return True
    if lower.startswith(("data/qdrant_storage/", "data/processed/", "data/eval/reports/")):
        return True
    if lower.startswith("data/raw/") and lower != "data/raw/manifest.json":
        return True
    return lower.endswith((".db", ".db-wal", ".db-shm"))


def evaluate_hook_payload(payload: dict[str, Any]) -> dict[str, Any]:
    """Return protojson PreToolUse decision dict (``{}`` allows transparently)."""
    tool_call = payload.get("toolCall")
    if not isinstance(tool_call, dict) or tool_call.get("name") != "run_command":
        return {}
    args = tool_call.get("args")
    if not isinstance(args, dict):
        return {}

    cmd_line = str(args.get("CommandLine") or "")
    if not _GIT_ADD_OR_COMMIT_RE.search(cmd_line):
        return {}

    # 1. Explicit forbidden path check on command line
    if m := _FORBIDDEN_PATH_RE.search(cmd_line):
        return {
            "decision": "deny",
            "reason": (
                f"Blocked git operation referencing forbidden secret/runtime path "
                f"({m.group(1).strip()}). Per AGENTS.md, never stage .env, SQLite DBs, "
                "Qdrant storage, or processed outputs."
            ),
        }
    if m_raw := _RAW_BINARY_RE.search(cmd_line):
        return {
            "decision": "deny",
            "reason": (
                f"Blocked git operation referencing raw corpus binary ({m_raw.group(0).strip()}). "
                "Only data/raw/manifest.json may be committed."
            ),
        }

    # 2. Staged-file audit & main-branch commit check
    if _GIT_COMMIT_RE.search(cmd_line):
        target_dir = _resolve_target_dir(cmd_line, str(payload.get("cwd") or ""))
        staged_raw = _git_output(target_dir, ["diff", "--cached", "--name-only"])
        staged_files = [ln.strip() for ln in staged_raw.splitlines() if ln.strip()]

        forbidden_staged = [f for f in staged_files if _is_forbidden_staged_path(f)]
        if forbidden_staged:
            sample = ", ".join(forbidden_staged[:5])
            return {
                "decision": "deny",
                "reason": (
                    f"Blocked git commit containing forbidden staged file(s): {sample}. "
                    "Unstage them with `git reset HEAD <file>` before committing."
                ),
            }

        branch = _git_output(target_dir, ["rev-parse", "--abbrev-ref", "HEAD"])
        touches_code = any(f.replace("\\", "/").startswith(_CODE_PREFIXES) for f in staged_files)
        if branch == "main" and touches_code:
            return {
                "decision": "ask",
                "reason": (
                    "Direct commit to `main` touching src/scripts/tests detected. "
                    "Per AGENTS.md, prefer an isolated worktree "
                    "(`uv run python scripts/dev_worktree.py create <slug>`)."
                ),
            }

    return {}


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
