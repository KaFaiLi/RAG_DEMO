"""Antigravity PostToolUse hook tracking branch/PR ownership for bidirectional PR routing.

Reads the PostToolUse JSON payload from stdin, records branch -> conversationId
and recent PR comment/review actor timestamps in the rag-demo-pr-trigger sidecar
data directory, and always emits ``{}`` on stdout per the protojson hook contract.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

_TRIGGER_SUBSTRINGS = ("gh pr", "git push", "git worktree", "git checkout", "git switch")
_IGNORED_BRANCHES = {"", "main", "master", "head"}

_BRANCH_FLAG_RE = re.compile(
    r"(?:git\s+worktree\s+add\s+(?:\S+\s+)?-[bB]\s+|git\s+checkout\s+-[bB]\s+|git\s+switch\s+-[cC]\s+|--head(?:=|\s+))"
    r"['\"]?([A-Za-z0-9._/\-]+)['\"]?"
)
_GIT_PUSH_BRANCH_RE = re.compile(
    r"git\s+(?:-C\s+\S+\s+)?push\s+(?:-[uU]\s+|--set-upstream\s+)?origin\s+['\"]?([A-Za-z0-9._/\-]+)['\"]?"
)
_CD_DIR_RE = re.compile(
    r"(?:Push-Location|Set-Location|cd|git\s+-C)\s+['\"]?([^'\"\r\n;|]+?)['\"]?(?=\s*(?:;|\||$|\s+-))"
    r"|(?:Push-Location|Set-Location|cd)\s+['\"]?([^'\"\r\n;|]+)['\"]?",
    re.IGNORECASE,
)
_PR_ACTION_RE = re.compile(r"gh\s+pr\s+(comment|review)\s+(\d+)\b", re.IGNORECASE)
_PR_CREATE_RE = re.compile(r"gh\s+pr\s+create\b", re.IGNORECASE)


def _state_file_path() -> Path:
    data_dir = os.environ.get("ANTIGRAVITY_PR_TRIGGER_DATA_DIR")
    if data_dir:
        return Path(data_dir) / "pr_owners.json"
    return (
        Path.home()
        / ".gemini"
        / "antigravity"
        / "sidecar_data"
        / "rag-demo-pr-trigger"
        / "data"
        / "pr_owners.json"
    )


def _load_state(path: Path) -> dict[str, Any]:
    if path.exists():
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                return raw
        except Exception:
            pass
    return {"branches": {}, "prs": {}, "recent_actor_actions": []}


def _save_state(path: Path, state: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(state, indent=2), encoding="utf-8")
    tmp.replace(path)


def _git_branch_in_dir(directory: Path) -> str:
    if not directory.exists():
        return ""
    try:
        out = subprocess.check_output(
            ["git", "-C", str(directory), "rev-parse", "--abbrev-ref", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=3,
        ).strip()
        return "" if out.lower() in _IGNORED_BRANCHES else out
    except Exception:
        return ""


def _detect_branch_and_dir(cmd_line: str, base_cwd: str) -> tuple[str, str]:
    cwd_path = Path(base_cwd) if base_cwd else Path.cwd()
    target_dir = cwd_path

    for match in _CD_DIR_RE.finditer(cmd_line):
        raw_dir = (match.group(1) or match.group(2) or "").strip()
        if not raw_dir:
            continue
        candidate = Path(raw_dir)
        if not candidate.is_absolute():
            candidate = (cwd_path / candidate).resolve()
        if candidate.exists():
            target_dir = candidate

    for regex in (_BRANCH_FLAG_RE, _GIT_PUSH_BRANCH_RE):
        m = regex.search(cmd_line)
        if m:
            branch = m.group(1).strip()
            if ":" in branch:
                branch = branch.split(":")[-1].strip()
            if branch.lower() not in _IGNORED_BRANCHES:
                return branch, str(target_dir)

    branch = _git_branch_in_dir(target_dir)
    if branch:
        return branch, str(target_dir)

    return _git_branch_in_dir(cwd_path), str(cwd_path)


def _lookup_open_pr_number(branch: str, repo_dir: str) -> int | None:
    if not branch:
        return None
    try:
        out = subprocess.check_output(
            ["gh", "pr", "list", "--state", "open", "--head", branch, "--json", "number"],
            cwd=repo_dir or None,
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        )
        items = json.loads(out)
        if isinstance(items, list) and items and isinstance(items[0], dict):
            num = items[0].get("number")
            if isinstance(num, int):
                return num
    except Exception:
        pass
    return None


def process_hook_payload(payload: dict[str, Any], state_path: Path | None = None) -> bool:
    """Inspect a PostToolUse payload and persist PR/branch session ownership if matched."""
    if payload.get("error"):
        return False

    conversation_id = str(payload.get("conversationId") or "").strip()
    if not conversation_id:
        return False

    tool_call = payload.get("toolCall")
    if not isinstance(tool_call, dict) or tool_call.get("name") != "run_command":
        return False

    args = tool_call.get("args")
    if not isinstance(args, dict):
        return False

    cmd_line = str(args.get("CommandLine") or "")
    cmd_lower = cmd_line.lower()
    if not any(tok in cmd_lower for tok in _TRIGGER_SUBSTRINGS):
        return False

    path = state_path or _state_file_path()
    now = time.time()
    updated = False
    state = _load_state(path)
    branches = state.setdefault("branches", {})
    prs = state.setdefault("prs", {})
    recent_actions: list[dict[str, Any]] = state.setdefault("recent_actor_actions", [])

    # Record gh pr comment / gh pr review actor so same-account replies don't self-loop
    for action_match in _PR_ACTION_RE.finditer(cmd_line):
        kind = action_match.group(1).lower()
        pr_num = int(action_match.group(2))
        recent_actions.append(
            {
                "pr": pr_num,
                "kind": kind,
                "conversation_id": conversation_id,
                "ts": now,
            }
        )
        updated = True

    # Record branch -> author conversationId on branch creation, push, or PR creation
    is_author_branch_op = any(
        k in cmd_lower
        for k in ("git worktree add", "git checkout", "git switch", "git push", "gh pr create")
    )
    if is_author_branch_op:
        base_cwd = str(payload.get("cwd") or "")
        branch, resolved_dir = _detect_branch_and_dir(cmd_line, base_cwd)
        if branch:
            branches[branch] = {
                "conversation_id": conversation_id,
                "worktree_dir": resolved_dir,
                "updated_at": now,
            }
            updated = True
            if _PR_CREATE_RE.search(cmd_line):
                pr_num_opt = _lookup_open_pr_number(branch, resolved_dir)
                if pr_num_opt is not None:
                    prs[str(pr_num_opt)] = {
                        "conversation_id": conversation_id,
                        "branch": branch,
                        "worktree_dir": resolved_dir,
                        "updated_at": now,
                    }

    if updated:
        # Prune actor actions older than 10 minutes and cap list size
        state["recent_actor_actions"] = [
            entry
            for entry in recent_actions
            if isinstance(entry, dict) and (now - float(entry.get("ts", 0.0))) < 600.0
        ][-100:]
        _save_state(path, state)

    return updated


def main() -> int:
    try:
        raw = sys.stdin.read()
        if raw.strip():
            payload = json.loads(raw)
            if isinstance(payload, dict):
                process_hook_payload(payload)
    except Exception:
        pass
    finally:
        sys.stdout.write("{}\n")
        sys.stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
