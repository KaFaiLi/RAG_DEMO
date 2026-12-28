"""Antigravity PostToolUse hook tracking branch/PR ownership for bidirectional PR routing.

Reads the PostToolUse JSON payload from stdin, records branch -> conversationId
and recent PR comment/review actor timestamps in the rag-demo-pr-trigger sidecar
data directory (using an exclusive advisory file lock), prunes entries on
``git worktree remove``, and always emits ``{}`` on stdout per the protojson
hook contract.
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

# Allow direct script invocation (`python scripts/record_pr_session.py`) as well as package import
_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

from _state_lock import locked_json_update  # noqa: E402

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
_WT_REMOVE_RE = re.compile(
    r"git\s+(?:-C\s+\S+\s+)?worktree\s+remove\s+(?:--force\s+|-f\s+)?['\"]?([^'\"\r\n;|\s]+)['\"]?",
    re.IGNORECASE,
)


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


def _git_branch_in_dir(directory: Path) -> str:
    if not directory.exists():
        return ""
    try:
        out = subprocess.check_output(
            ["git", "-C", str(directory), "rev-parse", "--abbrev-ref", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
            encoding="utf-8",
            errors="replace",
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
            encoding="utf-8",
            errors="replace",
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


def _norm_path_key(raw: str, base_cwd: str) -> str:
    p = Path(raw)
    if not p.is_absolute() and base_cwd:
        p = Path(base_cwd) / p
    return str(p.resolve()).lower()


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
    base_cwd = str(payload.get("cwd") or "")
    now = time.time()

    # Pre-compute external lookups outside the lock so lock hold time stays sub-millisecond
    pr_actions = [(m.group(1).lower(), int(m.group(2))) for m in _PR_ACTION_RE.finditer(cmd_line)]
    removed_wts = [_norm_path_key(m.group(1), base_cwd) for m in _WT_REMOVE_RE.finditer(cmd_line)]

    is_author_branch_op = any(
        k in cmd_lower
        for k in ("git worktree add", "git checkout", "git switch", "git push", "gh pr create")
    )
    detected_branch = ""
    resolved_dir = ""
    pr_num_opt: int | None = None
    if is_author_branch_op:
        detected_branch, resolved_dir = _detect_branch_and_dir(cmd_line, base_cwd)
        if detected_branch and _PR_CREATE_RE.search(cmd_line):
            pr_num_opt = _lookup_open_pr_number(detected_branch, resolved_dir)

    did_update = False

    def _mutate(state: dict[str, Any]) -> bool:
        nonlocal did_update
        branches: dict[str, Any] = state.setdefault("branches", {})
        prs: dict[str, Any] = state.setdefault("prs", {})
        recent_actions: list[dict[str, Any]] = state.setdefault("recent_actor_actions", [])
        updated = False

        for kind, pr_num in pr_actions:
            recent_actions.append(
                {
                    "pr": pr_num,
                    "kind": kind,
                    "conversation_id": conversation_id,
                    "ts": now,
                }
            )
            updated = True

        for removed_key in removed_wts:
            for br_name in list(branches.keys()):
                entry = branches.get(br_name)
                if (
                    isinstance(entry, dict)
                    and entry.get("worktree_dir")
                    and _norm_path_key(str(entry["worktree_dir"]), base_cwd) == removed_key
                ):
                    branches.pop(br_name, None)
                    updated = True
            for pr_key in list(prs.keys()):
                entry = prs.get(pr_key)
                if (
                    isinstance(entry, dict)
                    and entry.get("worktree_dir")
                    and _norm_path_key(str(entry["worktree_dir"]), base_cwd) == removed_key
                ):
                    prs.pop(pr_key, None)
                    updated = True

        if detected_branch:
            branches[detected_branch] = {
                "conversation_id": conversation_id,
                "worktree_dir": resolved_dir,
                "updated_at": now,
            }
            updated = True
            if pr_num_opt is not None:
                existing_pr = prs.get(str(pr_num_opt))
                reviewer_id = (
                    str(existing_pr.get("reviewer_conversation_id") or "")
                    if isinstance(existing_pr, dict)
                    else ""
                )
                pr_record: dict[str, Any] = {
                    "conversation_id": conversation_id,
                    "branch": detected_branch,
                    "worktree_dir": resolved_dir,
                    "updated_at": now,
                }
                if reviewer_id:
                    pr_record["reviewer_conversation_id"] = reviewer_id
                prs[str(pr_num_opt)] = pr_record

        if updated:
            state["recent_actor_actions"] = [
                entry
                for entry in recent_actions
                if isinstance(entry, dict) and (now - float(entry.get("ts", 0.0))) < 600.0
            ][-100:]
            did_update = True
        return updated

    locked_json_update(path, _mutate)
    return did_update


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
