"""Bidirectional event-driven GitHub PR, CI & Issue webhook router for Antigravity.

Uses ``gh webhook forward`` (outbound WebSocket from GitHub, zero cron/polling)
to subscribe to ``pull_request``, ``pull_request_review``,
``pull_request_review_comment``, ``issue_comment``, ``workflow_run``, and
``issues`` events and automate the full agentic development loop:

  1. New / updated PRs (``opened``, ``reopened``, ``ready_for_review``, ``synchronize``)
     -> Per-PR ephemeral Reviewer conversation (reused across ``synchronize`` pushes;
        configurable ``--reviewer-mode per_pr|pinned``).
  2. Reviewer feedback (PR reviews & comments on open, unmerged PRs)
     -> Original Author conversation (resolved via ``<!-- agy-session: <id> -->``
        or ``pr_owners.json``) with multi-layer loop prevention.
  3. Post-merge deterministic reaper (``pull_request`` ``closed`` with ``merged=true``)
     -> Automatically removes clean author worktrees under ``.worktrees/``, deletes
        local feature branches, fast-forwards clean local ``main``, optionally
        archives the per-PR reviewer conversation, and prunes ``pr_owners.json``.
        Alerts the Author session only if dirty files or Windows locks block cleanup.
  4. CI failure auto-heal (``workflow_run`` ``completed`` with ``failure``/``timed_out``)
     -> Fetches failed job logs via ``gh run view --log-failed`` and routes them
        directly to the Author session before the Reviewer spends tokens.
  5. Issue-to-PR dispatch (``issues`` ``labeled`` with ``agent-ready``)
     -> Spawns a fresh Author conversation to implement the issue in a worktree PR.
"""

from __future__ import annotations

import argparse
import hashlib
import hmac
import json
import os
import re
import secrets
import shutil
import signal
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

# Support both in-repo import (`.agents/sidecar/`) and standalone sidecar deployment
_THIS_DIR = Path(__file__).resolve().parent
_SCRIPTS_DIR = _THIS_DIR.parent / "scripts"
for _candidate_dir in (_THIS_DIR, _SCRIPTS_DIR):
    if _candidate_dir.exists() and str(_candidate_dir) not in sys.path:
        sys.path.insert(0, str(_candidate_dir))

from _state_lock import load_json_state, locked_json_update  # noqa: E402

_FORWARDED_EVENTS = (
    "pull_request,pull_request_review,pull_request_review_comment,issue_comment,workflow_run,issues"
)
_UUID_RE = re.compile(
    r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b"
)
_SESSION_TAG_RE = re.compile(r"<!--\s*agy-session:\s*([0-9a-fA-F\-]{36})\s*-->")
_AUTHOR_REPLY_LINE_RE = re.compile(r"(?m)^\s*<!--\s*agy-author-reply\s*-->\s*$", re.IGNORECASE)
_LGTM_LINE_RE = re.compile(r"(?m)^\s*<!--\s*agy-lgtm\s*-->\s*$", re.IGNORECASE)
_LGTM_MERGE_RE = re.compile(r"^\s*lgtm\b", re.IGNORECASE)


def _log(msg: str) -> None:
    ts = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    print(f"[{ts}] [pr-webhook-trigger] {msg}", flush=True)


def _utf8_env() -> dict[str, str]:
    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    return env


def _resolve_gh_binary() -> str:
    found = shutil.which("gh")
    if found:
        return found
    win_default = Path(r"C:\Program Files\GitHub CLI\gh.exe")
    if win_default.exists():
        return str(win_default)
    raise FileNotFoundError("GitHub CLI ('gh') not found on PATH.")


def _cleanup_stale_cli_webhooks(gh_bin: str, repo: str) -> None:
    """Remove any leftover ephemeral 'cli' forwarder hooks on Windows restarts/shutdowns."""
    try:
        out = subprocess.check_output(
            [gh_bin, "api", f"repos/{repo}/hooks"],
            stderr=subprocess.DEVNULL,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=_utf8_env(),
            timeout=15,
        )
        hooks = json.loads(out)
        if not isinstance(hooks, list):
            return
        for hook in hooks:
            if isinstance(hook, dict) and hook.get("name") == "cli" and hook.get("id"):
                hid = hook["id"]
                subprocess.run(
                    [gh_bin, "api", "-X", "DELETE", f"repos/{repo}/hooks/{hid}"],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    env=_utf8_env(),
                    timeout=15,
                    check=False,
                )
                _log(f"Cleaned ephemeral forwarder webhook id={hid} on {repo}.")
    except Exception as exc:
        _log(f"Note: webhook cleanup check skipped ({exc}).")


def _resolve_agentapi_cmd() -> list[str]:
    exe = os.environ.get("ANTIGRAVITY_AGENTAPI_EXE")
    if exe and Path(exe).exists():
        return [exe, "agentapi"]
    found = shutil.which("agentapi") or shutil.which("agentapi.bat")
    if found and not found.lower().endswith(".bat"):
        return [found]
    ls_default = (
        Path.home()
        / "AppData"
        / "Local"
        / "Programs"
        / "antigravity"
        / "resources"
        / "bin"
        / "language_server.exe"
    )
    if ls_default.exists():
        return [str(ls_default), "agentapi"]
    if found:
        return [found]
    bat_fallback = Path.home() / ".gemini" / "antigravity" / "bin" / "agentapi.bat"
    if bat_fallback.exists():
        return [str(bat_fallback)]
    raise FileNotFoundError("Antigravity 'agentapi' executable not found.")


def _call_conversation_service(method: str, body: dict[str, Any]) -> dict[str, Any] | None:
    """Invoke local Antigravity ConversationService over Connect HTTP+JSON when env vars exist."""
    ls_addr = os.environ.get("ANTIGRAVITY_LS_ADDRESS", "").strip()
    csrf = os.environ.get("ANTIGRAVITY_CSRF_TOKEN", "").strip()
    if not ls_addr or not csrf:
        return None
    url = f"http://{ls_addr}/product.v1.ConversationService/{method}"
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Connect-Protocol-Version": "1",
            "x-antigravity-csrf-token": csrf,
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            parsed = json.loads(raw)
            return parsed if isinstance(parsed, dict) else None
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError) as exc:
        _log(f"ConversationService/{method} unavailable ({exc}); falling back to agentapi.")
        return None


def _archive_conversation(conversation_id: str, *, dry_run: bool = False) -> bool:
    cid = conversation_id.strip()
    if not cid:
        return False
    if dry_run:
        _log(f"[DRY-RUN] Would archive reviewer conversation {cid}.")
        return True
    resp = _call_conversation_service(
        "UpdateConversation",
        {"conversationId": cid, "annotations": {"archived": True}},
    )
    if resp is not None:
        _log(f"Archived reviewer conversation {cid}.")
        return True
    return False


class DeliveryDeduplicator:
    """Persistently tracks processed PR/CI/issue event keys so retries do not double-fire."""

    def __init__(self, state_path: Path, max_entries: int = 500) -> None:
        self.state_path = state_path
        self.max_entries = max_entries
        self._lock = threading.Lock()
        self._seen: list[str] = []
        self._load()

    def _load(self) -> None:
        if not self.state_path.exists():
            return
        try:
            data = json.loads(self.state_path.read_text(encoding="utf-8"))
            if isinstance(data, list):
                self._seen = [str(x) for x in data[-self.max_entries :]]
        except Exception as exc:
            _log(f"Warning: could not read state file {self.state_path}: {exc}")

    def mark_if_new(self, key: str) -> bool:
        with self._lock:
            if key in self._seen:
                return False
            self._seen.append(key)
            if len(self._seen) > self.max_entries:
                self._seen = self._seen[-self.max_entries :]
            try:
                self.state_path.parent.mkdir(parents=True, exist_ok=True)
                self.state_path.write_text(json.dumps(self._seen, indent=2), encoding="utf-8")
            except Exception as exc:
                _log(f"Warning: could not persist state file {self.state_path}: {exc}")
            return True


def _extract_session_tag(pr_body: str | None) -> str | None:
    if not pr_body:
        return None
    m = _SESSION_TAG_RE.search(pr_body)
    return m.group(1).strip() if m else None


def _record_owner_from_pr_payload(
    owners_path: Path,
    pr_num: int | str,
    head_ref: str,
    session_id: str,
) -> None:
    now = time.time()

    def _mutate(state: dict[str, Any]) -> bool:
        prs: dict[str, Any] = state.setdefault("prs", {})
        branches: dict[str, Any] = state.setdefault("branches", {})
        existing_pr = prs.get(str(pr_num))
        existing_branch = branches.get(head_ref) if head_ref else None
        worktree_dir = ""
        if isinstance(existing_pr, dict) and existing_pr.get("worktree_dir"):
            worktree_dir = str(existing_pr["worktree_dir"])
        elif isinstance(existing_branch, dict) and existing_branch.get("worktree_dir"):
            worktree_dir = str(existing_branch["worktree_dir"])

        reviewer_id = (
            str(existing_pr.get("reviewer_conversation_id") or "")
            if isinstance(existing_pr, dict)
            else ""
        )
        pr_record: dict[str, Any] = {
            "conversation_id": session_id,
            "branch": head_ref,
            "worktree_dir": worktree_dir,
            "updated_at": now,
        }
        if reviewer_id:
            pr_record["reviewer_conversation_id"] = reviewer_id
        prs[str(pr_num)] = pr_record
        if head_ref:
            branches[head_ref] = {
                "conversation_id": session_id,
                "worktree_dir": worktree_dir,
                "updated_at": now,
            }
        return True

    try:
        locked_json_update(owners_path, _mutate)
    except Exception as exc:
        _log(f"Warning: could not update {owners_path}: {exc}")


def _record_pr_reviewer_session(
    owners_path: Path,
    pr_num: int | str,
    head_ref: str,
    reviewer_conversation_id: str,
) -> None:
    if not reviewer_conversation_id.strip():
        return
    now = time.time()

    def _mutate(state: dict[str, Any]) -> bool:
        prs: dict[str, Any] = state.setdefault("prs", {})
        existing = prs.get(str(pr_num))
        record = dict(existing) if isinstance(existing, dict) else {}
        record["reviewer_conversation_id"] = reviewer_conversation_id.strip()
        if head_ref and not record.get("branch"):
            record["branch"] = head_ref
        record["updated_at"] = now
        prs[str(pr_num)] = record
        return True

    try:
        locked_json_update(owners_path, _mutate)
    except Exception as exc:
        _log(f"Warning: could not persist reviewer session for PR #{pr_num}: {exc}")


def get_pr_reviewer_session(owners_path: Path, pr_num: int | str) -> str:
    state = load_json_state(owners_path)
    prs = state.get("prs")
    if isinstance(prs, dict):
        entry = prs.get(str(pr_num))
        if isinstance(entry, dict) and entry.get("reviewer_conversation_id"):
            return str(entry["reviewer_conversation_id"]).strip()
    return ""


def prune_pr_owner_entry(owners_path: Path, pr_num: int | str, head_ref: str) -> None:
    def _mutate(state: dict[str, Any]) -> bool:
        changed = False
        prs = state.get("prs")
        if isinstance(prs, dict) and str(pr_num) in prs:
            prs.pop(str(pr_num), None)
            changed = True
        branches = state.get("branches")
        if head_ref and isinstance(branches, dict) and head_ref in branches:
            branches.pop(head_ref, None)
            changed = True
        return changed

    try:
        locked_json_update(owners_path, _mutate)
    except Exception as exc:
        _log(f"Warning: failed pruning pr_owners.json for PR #{pr_num}: {exc}")


def resolve_pr_author_session(
    owners_path: Path,
    pr_num: int | str,
    head_ref: str,
    pr_body: str | None,
) -> tuple[str | None, str]:
    """Resolve ``(author_conversation_id, worktree_dir)`` from PR body tag or hook state."""
    state = load_json_state(owners_path)
    prs = state.get("prs") if isinstance(state.get("prs"), dict) else {}
    branches = state.get("branches") if isinstance(state.get("branches"), dict) else {}

    pr_entry = prs.get(str(pr_num)) if isinstance(prs, dict) else None
    br_entry = branches.get(head_ref) if (head_ref and isinstance(branches, dict)) else None
    worktree_dir = ""
    if isinstance(pr_entry, dict) and pr_entry.get("worktree_dir"):
        worktree_dir = str(pr_entry["worktree_dir"])
    elif isinstance(br_entry, dict) and br_entry.get("worktree_dir"):
        worktree_dir = str(br_entry["worktree_dir"])

    tagged = _extract_session_tag(pr_body)
    if tagged:
        return tagged, worktree_dir

    if isinstance(pr_entry, dict) and pr_entry.get("conversation_id"):
        return str(pr_entry["conversation_id"]).strip(), worktree_dir
    if isinstance(br_entry, dict) and br_entry.get("conversation_id"):
        return str(br_entry["conversation_id"]).strip(), worktree_dir

    return None, worktree_dir


def is_self_authored_action(
    owners_path: Path,
    pr_num: int,
    author_conversation_id: str,
    window_seconds: float = 75.0,
) -> bool:
    """Return True if ``author_conversation_id`` just posted a comment/review on ``pr_num``."""
    state = load_json_state(owners_path)
    actions = state.get("recent_actor_actions")
    if not isinstance(actions, list):
        return False
    now = time.time()
    for item in reversed(actions):
        if not isinstance(item, dict):
            continue
        ts = float(item.get("ts") or 0.0)
        if (now - ts) > window_seconds:
            continue
        if (
            int(item.get("pr") or -1) == pr_num
            and str(item.get("conversation_id") or "").strip() == author_conversation_id
        ):
            return True
    return False


def is_loop_marker_present(body: str) -> bool:
    """Return True for standalone author-reply or closing reviewer LGTM markers."""
    if not body or not body.strip():
        return True
    if _AUTHOR_REPLY_LINE_RE.search(body) or _LGTM_LINE_RE.search(body):
        return True
    return bool(_LGTM_MERGE_RE.match(body) and "merg" in body.lower())


def is_safe_worktree_path(candidate: Path, workspace_dir: Path) -> bool:
    """Allow cleanup strictly inside ``<workspace>/.worktrees/*`` or sibling ``<repo>-*``."""
    try:
        cand = candidate.resolve()
        ws = workspace_dir.resolve()
    except OSError:
        return False
    if cand == ws:
        return False
    managed_dir = (ws / ".worktrees").resolve()
    try:
        rel = cand.relative_to(managed_dir)
        return len(rel.parts) >= 1
    except ValueError:
        return cand.parent == ws.parent and cand.name.startswith(f"{ws.name}-")


def _find_worktree_for_branch(workspace_dir: Path, head_ref: str) -> Path | None:
    if not head_ref:
        return None
    try:
        out = subprocess.check_output(
            ["git", "-C", str(workspace_dir), "worktree", "list", "--porcelain"],
            stderr=subprocess.DEVNULL,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=_utf8_env(),
            timeout=15,
        )
    except Exception:
        return None

    target_ref = f"refs/heads/{head_ref}"
    current_path: str = ""
    for line in out.splitlines():
        s = line.strip()
        if not s:
            current_path = ""
            continue
        if s.startswith("worktree "):
            current_path = s[len("worktree ") :].strip()
        elif s.startswith("branch ") and s[len("branch ") :].strip() == target_ref and current_path:
            return Path(current_path)
    return None


def reap_merged_pr_worktree(
    workspace_dir: Path,
    owners_path: Path,
    pr_num: int,
    head_ref: str,
    *,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Deterministically clean up a clean merged PR worktree, delete its local branch & sync main."""
    result: dict[str, Any] = {
        "status": "no_worktree",
        "worktree": "",
        "branch_deleted": False,
        "main_updated": False,
        "error": "",
    }
    _, recorded_wt = resolve_pr_author_session(owners_path, pr_num, head_ref, None)

    wt_candidate = _find_worktree_for_branch(workspace_dir, head_ref)
    if wt_candidate is None and recorded_wt:
        p = Path(recorded_wt)
        if p.exists():
            wt_candidate = p

    if wt_candidate is not None:
        result["worktree"] = str(wt_candidate)
        if not is_safe_worktree_path(wt_candidate, workspace_dir):
            result["status"] = "unsafe_path"
            result["error"] = f"Refusing to remove non-worktree path: {wt_candidate}"
            return result

        if wt_candidate.exists():
            status_proc = subprocess.run(
                ["git", "-C", str(wt_candidate), "status", "--porcelain"],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                env=_utf8_env(),
                timeout=15,
                check=False,
            )
            dirty_lines = [ln for ln in status_proc.stdout.splitlines() if ln.strip()]
            if dirty_lines:
                result["status"] = "dirty"
                result["error"] = f"{len(dirty_lines)} uncommitted change(s) present."
                return result

            if dry_run:
                result["status"] = "dry_run_remove"
                return result

            rm_proc = subprocess.run(
                ["git", "-C", str(workspace_dir), "worktree", "remove", str(wt_candidate)],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                env=_utf8_env(),
                timeout=120,
                check=False,
            )
            if rm_proc.returncode != 0:
                result["status"] = "locked"
                result["error"] = rm_proc.stderr.strip() or f"exit code {rm_proc.returncode}"
                return result
            result["status"] = "removed"

    if dry_run:
        return result

    subprocess.run(
        ["git", "-C", str(workspace_dir), "worktree", "prune"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        env=_utf8_env(),
        timeout=30,
        check=False,
    )

    if head_ref and head_ref not in {"main", "master"}:
        br_proc = subprocess.run(
            ["git", "-C", str(workspace_dir), "branch", "-D", head_ref],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=_utf8_env(),
            timeout=15,
            check=False,
        )
        result["branch_deleted"] = br_proc.returncode == 0

    # Best-effort fast-forward of local main when clean
    subprocess.run(
        ["git", "-C", str(workspace_dir), "fetch", "--prune", "origin"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        env=_utf8_env(),
        timeout=60,
        check=False,
    )
    head_proc = subprocess.run(
        ["git", "-C", str(workspace_dir), "rev-parse", "--abbrev-ref", "HEAD"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=_utf8_env(),
        timeout=10,
        check=False,
    )
    if head_proc.stdout.strip() == "main":
        main_st = subprocess.run(
            ["git", "-C", str(workspace_dir), "status", "--porcelain"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=_utf8_env(),
            timeout=10,
            check=False,
        )
        if not main_st.stdout.strip():
            ff_proc = subprocess.run(
                ["git", "-C", str(workspace_dir), "pull", "--ff-only", "origin", "main"],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                env=_utf8_env(),
                timeout=30,
                check=False,
            )
            result["main_updated"] = ff_proc.returncode == 0

    prune_pr_owner_entry(owners_path, pr_num, head_ref)
    return result


def _fetch_live_pr(gh_bin: str, repo: str, pr_num: int) -> dict[str, Any] | None:
    try:
        out = subprocess.check_output(
            [gh_bin, "api", f"repos/{repo}/pulls/{pr_num}"],
            stderr=subprocess.DEVNULL,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=_utf8_env(),
            timeout=15,
        )
        data = json.loads(out)
        return data if isinstance(data, dict) else None
    except Exception as exc:
        _log(f"Warning: failed fetching live PR #{pr_num}: {exc}")
        return None


def _lookup_open_pr_by_branch(gh_bin: str, repo: str, head_branch: str) -> int | None:
    if not head_branch:
        return None
    try:
        out = subprocess.check_output(
            [
                gh_bin,
                "pr",
                "list",
                "--repo",
                repo,
                "--state",
                "open",
                "--head",
                head_branch,
                "--json",
                "number",
            ],
            stderr=subprocess.DEVNULL,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=_utf8_env(),
            timeout=15,
        )
        items = json.loads(out)
        if isinstance(items, list) and items and isinstance(items[0], dict):
            num = items[0].get("number")
            if isinstance(num, int):
                return num
    except Exception:
        pass
    return None


def _fetch_failed_run_logs(gh_bin: str, repo: str, run_id: int, max_chars: int = 4000) -> str:
    try:
        proc = subprocess.run(
            [gh_bin, "run", "view", str(run_id), "--repo", repo, "--log-failed"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=_utf8_env(),
            timeout=25,
            check=False,
        )
        text = (proc.stdout or proc.stderr or "").strip()
        if len(text) > max_chars:
            return "... (truncated) ...\n" + text[-max_chars:]
        return text
    except Exception as exc:
        return f"(failed fetching CI logs: {exc})"


def _build_reviewer_prompt(
    repo: str,
    action: str,
    pr: dict[str, Any],
    workspace_dir: str,
) -> str:
    number = pr.get("number")
    title = str(pr.get("title") or "").strip()
    html_url = str(pr.get("html_url") or f"https://github.com/{repo}/pull/{number}")
    user_login = str((pr.get("user") or {}).get("login") or "unknown")
    head = pr.get("head") or {}
    base = pr.get("base") or {}
    head_ref = str(head.get("ref") or "")
    head_sha = str(head.get("sha") or "")[:7]
    base_ref = str(base.get("ref") or "main")

    header = (
        f"PR #{number} was updated with new commits (`{action}` @ `{head_sha}`) in `{repo}`:"
        if action == "synchronize"
        else f"New GitHub Pull Request event (`{action}`) received for `{repo}`:"
    )

    return (
        f"{header}\n"
        f"- **PR**: #{number} — {title}\n"
        f"- **URL**: {html_url}\n"
        f"- **Author**: `{user_login}`\n"
        f"- **Branches**: `{head_ref}` (`{head_sha}`) -> `{base_ref}`\n"
        f"- **Workspace**: `{workspace_dir}`\n\n"
        f"Follow the `rag-pr-review` skill (`.agents/skills/rag-pr-review/SKILL.md`) and `AGENTS.md` "
        f"(greenfield repo — backward compatibility is NOT required):\n"
        f"1. Fetch `origin` and inspect the PR commits, CI status, and diff (`gh pr view {number}`).\n"
        f"2. Verify code quality, invariants, `uv run pre-commit run --all-files`, `uv run pytest`, "
        f"`uv run python scripts/ci_eval_gate.py --check`, and merge compatibility against `{base_ref}` "
        f"in an isolated temporary worktree without disturbing existing author worktrees.\n"
        f"3. If clean and CI/checks pass, include `<!-- agy-lgtm -->` in your closing review comment "
        f"and squash-merge it; otherwise post an actionable review (`gh pr review {number} --comment "
        f"--body-file ...`) asking the author agent to update."
    )


def _build_author_feedback_prompt(
    repo: str,
    pr_num: int,
    pr_title: str,
    head_ref: str,
    worktree_dir: str,
    event_label: str,
    comment_url: str,
    location_hint: str,
    feedback_body: str,
) -> str:
    wt_line = f"- **Worktree**: `{worktree_dir}`\n" if worktree_dir else ""
    loc_line = f"- **Location**: `{location_hint}`\n" if location_hint else ""
    clipped_body = feedback_body.strip()[:6000]

    return (
        f"New review feedback ({event_label}) was posted on your Pull Request in `{repo}`:\n"
        f"- **PR**: #{pr_num} — {pr_title}\n"
        f"- **Branch**: `{head_ref}`\n"
        f"{wt_line}"
        f"{loc_line}"
        f"- **Link**: {comment_url}\n\n"
        f"### Review Feedback\n"
        f"{clipped_body}\n\n"
        f"### Instructions\n"
        f"1. Address the requested changes on branch `{head_ref}` inside its git worktree "
        f"(backward compatibility is NOT required during active development per `AGENTS.md`).\n"
        f"2. Run `uv run pre-commit run --all-files` and `uv run pytest` in the worktree and fix any issues.\n"
        f"3. Commit and `git push` the updated branch (pushing automatically triggers CI & re-review), and "
        f"post a short reply summary on PR #{pr_num} containing `<!-- agy-author-reply -->` (using `--body-file`)."
    )


def _build_ci_failure_prompt(
    repo: str,
    pr_num: int,
    workflow_name: str,
    conclusion: str,
    head_branch: str,
    worktree_dir: str,
    run_url: str,
    failed_logs: str,
) -> str:
    wt_line = f"- **Worktree**: `{worktree_dir}`\n" if worktree_dir else ""
    return (
        f"GitHub Actions CI (`{workflow_name}`) ended with `{conclusion}` on your Pull Request in `{repo}`:\n"
        f"- **PR**: #{pr_num}\n"
        f"- **Branch**: `{head_branch}`\n"
        f"{wt_line}"
        f"- **Run URL**: {run_url}\n\n"
        f"### Failed Job Logs\n"
        f"```text\n{failed_logs}\n```\n\n"
        f"### Instructions\n"
        f"1. Diagnose and fix the CI failure on branch `{head_branch}` inside its git worktree.\n"
        f"2. Verify locally with `uv run pre-commit run --all-files`, `uv run pytest`, and "
        f"`uv run python scripts/ci_eval_gate.py --check`.\n"
        f"3. Commit and `git push` the fix (pushing automatically re-runs CI and notifies the Reviewer)."
    )


def _build_issue_dispatch_prompt(
    repo: str,
    issue: dict[str, Any],
    workspace_dir: str,
) -> str:
    num = issue.get("number")
    title = str(issue.get("title") or "").strip()
    html_url = str(issue.get("html_url") or f"https://github.com/{repo}/issues/{num}")
    body = str(issue.get("body") or "").strip()[:6000]
    return (
        f"A GitHub Issue in `{repo}` was labeled `agent-ready` for autonomous implementation:\n"
        f"- **Issue**: #{num} — {title}\n"
        f"- **URL**: {html_url}\n"
        f"- **Workspace**: `{workspace_dir}`\n\n"
        f"### Issue Description\n"
        f"{body or '(no description provided)'}\n\n"
        f"### Instructions\n"
        f"Follow `.agents/skills/rag-worktree-pr/SKILL.md` and `AGENTS.md`:\n"
        f"1. Create an isolated worktree via `uv run python scripts/dev_worktree.py create issue-{num} --branch feat/issue-{num}`.\n"
        f"2. Implement the requested change with offline tests in `tests/`.\n"
        f"3. Verify `uv run pre-commit run --all-files`, `uv run pytest`, and `uv run python scripts/ci_eval_gate.py --check`.\n"
        f"4. Open a PR linking `Closes #{num}` and include `<!-- agy-session: $env:ANTIGRAVITY_CONVERSATION_ID -->`."
    )


def _dispatch_to_agent(
    conversation_id: str,
    title: str,
    prompt: str,
    *,
    allow_fallback_new_conversation: bool = True,
    project_id: str = "",
    tags: list[str] | None = None,
    dry_run: bool = False,
) -> str | None:
    """Deliver ``prompt`` to an existing or newly created conversation; return conversation ID if known."""
    if dry_run:
        _log(f"[DRY-RUN] Would dispatch to conversation {conversation_id or '<new>'}: {title}")
        return conversation_id or "dry-run-conversation-id"

    agentapi = _resolve_agentapi_cmd()
    target = conversation_id.strip()

    if target:
        cmd = [*agentapi, "send-message", "--as-user", target, prompt]
        _log(f"Sending message to conversation {target} ({title})...")
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=_utf8_env(),
            check=False,
        )
        if proc.returncode == 0:
            _log(f"Delivered message to conversation {target}.")
            return target
        _log(
            f"Warning: send-message to {target} exited {proc.returncode} "
            f"(stderr={proc.stderr.strip()!r})."
        )
        if not allow_fallback_new_conversation:
            return None

    if not allow_fallback_new_conversation:
        return None

    # Prefer ConversationService/CreateConversation so the new conversation joins the project
    # and returns its exact conversationId for persistence.
    create_payload: dict[str, Any] = {
        "title": title,
        "prompt": [{"text": prompt}],
    }
    if project_id:
        create_payload["projectId"] = project_id
    if tags:
        create_payload["tags"] = tags
    cs_resp = _call_conversation_service("CreateConversation", create_payload)
    if isinstance(cs_resp, dict):
        conv_obj = cs_resp.get("conversation")
        if isinstance(conv_obj, dict) and conv_obj.get("id"):
            new_id = str(conv_obj["id"]).strip()
            _log(f"Started new conversation {new_id} via ConversationService ({title}).")
            return new_id

    fallback_cmd = [*agentapi, "new-conversation", f"--title={title}", "--", prompt]
    proc_fb = subprocess.run(
        fallback_cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=_utf8_env(),
        check=False,
    )
    if proc_fb.returncode == 0:
        combined = f"{proc_fb.stdout}\n{proc_fb.stderr}"
        m = _UUID_RE.search(combined)
        new_id = m.group(0) if m else ""
        _log(f"Started new conversation {new_id or '<unknown-id>'} via agentapi ({title}).")
        return new_id or None

    _log(
        f"Error: fallback new-conversation failed with code {proc_fb.returncode}: "
        f"{proc_fb.stderr.strip()}"
    )
    return None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Bidirectional GitHub PR/CI/Issue webhook router.")
    parser.add_argument("--repo", required=True, help="GitHub owner/repo, e.g. KaFaiLi/RAG_DEMO")
    parser.add_argument(
        "--conversation-id",
        default="",
        help="Pinned Reviewer conversation ID (used when --reviewer-mode=pinned)",
    )
    parser.add_argument(
        "--reviewer-mode",
        choices=["per_pr", "pinned"],
        default="per_pr",
        help="Spawn one isolated reviewer conversation per PR or reuse a single pinned thread",
    )
    parser.add_argument(
        "--project-id",
        default=os.environ.get("ANTIGRAVITY_PROJECT_ID", ""),
        help="Antigravity projectId for newly created reviewer/issue conversations",
    )
    parser.add_argument(
        "--issue-label",
        default="agent-ready",
        help="GitHub issue label that triggers autonomous issue-to-PR dispatch (empty disables)",
    )
    parser.add_argument(
        "--archive-reviewer-on-merge",
        action="store_true",
        default=True,
        help="Archive per-PR reviewer conversations after PR merge",
    )
    parser.add_argument(
        "--no-archive-reviewer-on-merge",
        action="store_false",
        dest="archive_reviewer_on_merge",
        help="Do not archive per-PR reviewer conversations after PR merge",
    )
    parser.add_argument(
        "--workspace",
        default="P:/Alan/Github/RAG_DEMO",
        help="Local repository workspace path referenced in prompts & worktree reaper",
    )
    parser.add_argument(
        "--actions",
        default="opened,reopened,ready_for_review,synchronize",
        help="Comma-separated pull_request actions routed to the Reviewer conversation",
    )
    parser.add_argument(
        "--merge-settle-seconds",
        type=float,
        default=2.5,
        help="Seconds to wait before checking if a commented PR was immediately merged",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Log routing decisions without invoking agentapi or deleting worktrees",
    )
    parser.add_argument(
        "--exit-after-ping",
        action="store_true",
        help="Exit 0 immediately after receiving a verified GitHub webhook ping",
    )
    args = parser.parse_args(argv)

    allowed_actions = {a.strip().lower() for a in args.actions.split(",") if a.strip()}
    workspace_path = Path(args.workspace)
    data_dir = Path(
        os.environ.get("ANTIGRAVITY_EXECUTABLE_DATA_DIR")
        or (
            Path.home()
            / ".gemini"
            / "antigravity"
            / "sidecar_data"
            / "rag-demo-pr-trigger"
            / "data"
        )
    )
    dedup = DeliveryDeduplicator(data_dir / "dispatched_prs.json")
    owners_path = data_dir / "pr_owners.json"
    gh_bin = _resolve_gh_binary()
    webhook_secret = secrets.token_hex(24)
    ping_received = threading.Event()

    def _dispatch_reviewer_async(
        pr_num: int,
        head_ref: str,
        conv_title: str,
        prompt: str,
    ) -> None:
        target_id = ""
        if args.reviewer_mode == "pinned":
            target_id = args.conversation_id.strip()
        else:
            target_id = get_pr_reviewer_session(owners_path, pr_num)

        resolved_id = _dispatch_to_agent(
            conversation_id=target_id,
            title=conv_title,
            prompt=prompt,
            allow_fallback_new_conversation=True,
            project_id=args.project_id,
            tags=["pr-review", f"pr-{pr_num}"],
            dry_run=args.dry_run,
        )
        if args.reviewer_mode == "per_pr" and resolved_id:
            _record_pr_reviewer_session(owners_path, pr_num, head_ref, resolved_id)

    def _handle_merged_pr_async(pr_num: int, head_ref: str, pr_body: str, pr_title: str) -> None:
        author_conv_id, _ = resolve_pr_author_session(owners_path, pr_num, head_ref, pr_body)
        reviewer_conv_id = get_pr_reviewer_session(owners_path, pr_num)

        reap_res = reap_merged_pr_worktree(
            workspace_dir=workspace_path,
            owners_path=owners_path,
            pr_num=pr_num,
            head_ref=head_ref,
            dry_run=args.dry_run,
        )
        _log(
            f"Post-merge cleanup for PR #{pr_num} ({head_ref}): "
            f"status={reap_res['status']}, branch_deleted={reap_res['branch_deleted']}, "
            f"main_updated={reap_res['main_updated']}"
        )

        if (
            args.reviewer_mode == "per_pr"
            and args.archive_reviewer_on_merge
            and reviewer_conv_id
            and reviewer_conv_id != args.conversation_id.strip()
        ):
            _archive_conversation(reviewer_conv_id, dry_run=args.dry_run)

        if reap_res["status"] in {"dirty", "locked"} and author_conv_id:
            notice = (
                f"PR #{pr_num} ({pr_title}) was merged into `main`, but automatic worktree "
                f"cleanup could not remove `{reap_res['worktree']}` "
                f"(`{reap_res['status']}`: {reap_res['error']}).\n\n"
                f"Please close any open Python/Qdrant/SQLite handles (or inspect uncommitted "
                f"files) and run `uv run python scripts/dev_worktree.py prune`."
            )
            _dispatch_to_agent(
                conversation_id=author_conv_id,
                title=f"Cleanup Needed for Merged PR #{pr_num}",
                prompt=notice,
                allow_fallback_new_conversation=False,
                dry_run=args.dry_run,
            )

    def _process_feedback_async(
        pr_num: int,
        event_label: str,
        comment_url: str,
        location_hint: str,
        body: str,
        initial_pr_obj: dict[str, Any],
    ) -> None:
        if args.merge_settle_seconds > 0:
            time.sleep(args.merge_settle_seconds)

        live_pr = _fetch_live_pr(gh_bin, args.repo, pr_num) or initial_pr_obj
        state = str(live_pr.get("state") or "open").lower()
        merged = bool(live_pr.get("merged", False))
        if merged or state != "open":
            _log(f"Skipping feedback on PR #{pr_num}: state='{state}', merged={merged}.")
            return

        head_ref = str((live_pr.get("head") or {}).get("ref") or "")
        pr_body = str(live_pr.get("body") or initial_pr_obj.get("body") or "")
        pr_title = str(live_pr.get("title") or initial_pr_obj.get("title") or f"PR #{pr_num}")

        author_conv_id, worktree_dir = resolve_pr_author_session(
            owners_path=owners_path,
            pr_num=pr_num,
            head_ref=head_ref,
            pr_body=pr_body,
        )
        if not author_conv_id:
            _log(
                f"No author conversationId found for PR #{pr_num} (branch='{head_ref}'); "
                f"add <!-- agy-session: <id> --> to PR body or push from workspace."
            )
            return

        reviewer_conv_id = (
            get_pr_reviewer_session(owners_path, pr_num) or args.conversation_id.strip()
        )
        if author_conv_id == reviewer_conv_id:
            _log(
                f"PR #{pr_num} owner matches reviewer conversation ({author_conv_id}); "
                f"skipping self-feedback dispatch."
            )
            return

        if is_self_authored_action(
            owners_path, pr_num=pr_num, author_conversation_id=author_conv_id
        ):
            _log(
                f"Skipping PR #{pr_num} comment/review authored by its own author session "
                f"({author_conv_id})."
            )
            return

        prompt = _build_author_feedback_prompt(
            repo=args.repo,
            pr_num=pr_num,
            pr_title=pr_title,
            head_ref=head_ref,
            worktree_dir=worktree_dir,
            event_label=event_label,
            comment_url=comment_url,
            location_hint=location_hint,
            feedback_body=body,
        )
        title = f"Address Review on PR #{pr_num}: {pr_title[:55]}"
        _dispatch_to_agent(
            conversation_id=author_conv_id,
            title=title,
            prompt=prompt,
            allow_fallback_new_conversation=False,
            dry_run=args.dry_run,
        )

    def _process_ci_failure_async(run_obj: dict[str, Any]) -> None:
        run_id = int(run_obj.get("id") or 0)
        head_branch = str(run_obj.get("head_branch") or "")
        workflow_name = str(run_obj.get("name") or "CI")
        conclusion = str(run_obj.get("conclusion") or "failure")
        run_url = str(run_obj.get("html_url") or "")

        pr_num: int | None = None
        prs = run_obj.get("pull_requests")
        if isinstance(prs, list) and prs and isinstance(prs[0], dict):
            raw_n = prs[0].get("number")
            if isinstance(raw_n, int):
                pr_num = raw_n
        if pr_num is None:
            pr_num = _lookup_open_pr_by_branch(gh_bin, args.repo, head_branch)
        if pr_num is None:
            _log(f"CI failure on branch '{head_branch}' (run={run_id}) has no open PR; skipping.")
            return

        live_pr = _fetch_live_pr(gh_bin, args.repo, pr_num) or {}
        if str(live_pr.get("state") or "open").lower() != "open":
            return

        pr_body = str(live_pr.get("body") or "")
        author_conv_id, worktree_dir = resolve_pr_author_session(
            owners_path=owners_path,
            pr_num=pr_num,
            head_ref=head_branch,
            pr_body=pr_body,
        )
        if not author_conv_id:
            _log(f"CI failure on PR #{pr_num} (run={run_id}): no author conversation found.")
            return

        failed_logs = _fetch_failed_run_logs(gh_bin, args.repo, run_id)
        prompt = _build_ci_failure_prompt(
            repo=args.repo,
            pr_num=pr_num,
            workflow_name=workflow_name,
            conclusion=conclusion,
            head_branch=head_branch,
            worktree_dir=worktree_dir,
            run_url=run_url,
            failed_logs=failed_logs,
        )
        _dispatch_to_agent(
            conversation_id=author_conv_id,
            title=f"Fix CI Failure on PR #{pr_num}: {workflow_name}",
            prompt=prompt,
            allow_fallback_new_conversation=False,
            dry_run=args.dry_run,
        )

    class WebhookHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *log_args: Any) -> None:
            return

        def do_POST(self) -> None:
            if self.path != "/webhook":
                self.send_error(HTTPStatus.NOT_FOUND)
                return

            length = int(self.headers.get("Content-Length") or "0")
            raw_body = self.rfile.read(length)

            sig_header = self.headers.get("X-Hub-Signature-256") or ""
            expected_sig = (
                "sha256="
                + hmac.new(
                    webhook_secret.encode("utf-8"),
                    raw_body,
                    hashlib.sha256,
                ).hexdigest()
            )
            if not sig_header or not hmac.compare_digest(sig_header, expected_sig):
                _log("Rejected request with invalid or missing X-Hub-Signature-256.")
                self.send_error(HTTPStatus.UNAUTHORIZED)
                return

            event_type = (self.headers.get("X-GitHub-Event") or "").strip().lower()
            delivery_id = (self.headers.get("X-GitHub-Delivery") or "").strip()

            try:
                payload = json.loads(raw_body.decode("utf-8"))
            except Exception as exc:
                _log(f"Invalid JSON payload: {exc}")
                self.send_error(HTTPStatus.BAD_REQUEST)
                return

            self.send_response(HTTPStatus.ACCEPTED)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(b'{"status":"accepted"}')

            if event_type == "ping":
                _log(f"Verified GitHub webhook ping (delivery={delivery_id}).")
                ping_received.set()
                return

            # Direction 1 & 3: pull_request lifecycle (review dispatch + post-merge reaper)
            if event_type == "pull_request":
                action = str(payload.get("action") or "").strip().lower()
                pr = payload.get("pull_request") or {}
                pr_num = pr.get("number") or payload.get("number")
                is_draft = bool(pr.get("draft", False))
                is_merged = bool(pr.get("merged", False))
                head_ref = str((pr.get("head") or {}).get("ref") or "")
                head_sha = str((pr.get("head") or {}).get("sha") or "")
                pr_body = str(pr.get("body") or "")
                pr_title = str(pr.get("title") or f"PR #{pr_num}")

                tagged_session = _extract_session_tag(pr_body)
                if tagged_session and isinstance(pr_num, int):
                    _record_owner_from_pr_payload(
                        owners_path, pr_num=pr_num, head_ref=head_ref, session_id=tagged_session
                    )

                if action == "closed" and is_merged and isinstance(pr_num, int):
                    dedup_key = f"{args.repo}#pr{pr_num}:merged:{head_sha}"
                    if dedup.mark_if_new(dedup_key):
                        threading.Thread(
                            target=_handle_merged_pr_async,
                            args=(pr_num, head_ref, pr_body, pr_title),
                            daemon=True,
                        ).start()
                    return

                if action not in allowed_actions:
                    _log(
                        f"Skipping PR #{pr_num} action='{action}' "
                        f"(allowed={sorted(allowed_actions)})."
                    )
                    return

                if is_draft and action != "ready_for_review":
                    _log(f"Skipping draft PR #{pr_num} until ready_for_review.")
                    return

                if not isinstance(pr_num, int):
                    return

                dedup_key = f"{args.repo}#pr{pr_num}:{action}:{head_sha}"
                if not dedup.mark_if_new(dedup_key):
                    _log(f"Duplicate PR event skipped for {dedup_key}.")
                    return

                prompt = _build_reviewer_prompt(
                    repo=args.repo,
                    action=action,
                    pr=pr,
                    workspace_dir=args.workspace,
                )
                conv_title = f"Review PR #{pr_num}: {pr_title[:60]}"
                threading.Thread(
                    target=_dispatch_reviewer_async,
                    args=(pr_num, head_ref, conv_title, prompt),
                    daemon=True,
                ).start()
                return

            # Direction 2: Reviewer -> Author (reviews & comments on open PRs)
            if event_type in {
                "pull_request_review",
                "pull_request_review_comment",
                "issue_comment",
            }:
                action = str(payload.get("action") or "").strip().lower()
                pr_obj: dict[str, Any] = {}
                body = ""
                comment_url = ""
                location_hint = ""
                item_id = ""
                event_label = event_type

                if event_type == "pull_request_review":
                    if action != "submitted":
                        return
                    review = payload.get("review") or {}
                    review_state = str(review.get("state") or "").lower()
                    if review_state == "approved":
                        _log("Ignoring approved pull_request_review without changes requested.")
                        return
                    pr_obj = payload.get("pull_request") or {}
                    body = str(review.get("body") or "")
                    comment_url = str(review.get("html_url") or pr_obj.get("html_url") or "")
                    item_id = f"review:{review.get('id')}"
                    event_label = f"PR Review ({review_state or 'commented'})"
                elif event_type == "pull_request_review_comment":
                    if action != "created":
                        return
                    comment = payload.get("comment") or {}
                    pr_obj = payload.get("pull_request") or {}
                    body = str(comment.get("body") or "")
                    comment_url = str(comment.get("html_url") or pr_obj.get("html_url") or "")
                    c_path = str(comment.get("path") or "")
                    c_line = comment.get("line") or comment.get("original_line")
                    location_hint = f"{c_path}:{c_line}" if (c_path and c_line) else c_path
                    item_id = f"review_comment:{comment.get('id')}"
                    event_label = "Inline Diff Comment"
                elif event_type == "issue_comment":
                    if action != "created":
                        return
                    issue = payload.get("issue") or {}
                    if "pull_request" not in issue:
                        return
                    comment = payload.get("comment") or {}
                    pr_obj = issue
                    body = str(comment.get("body") or "")
                    comment_url = str(comment.get("html_url") or issue.get("html_url") or "")
                    item_id = f"issue_comment:{comment.get('id')}"
                    event_label = "PR Comment"

                raw_num = pr_obj.get("number") or payload.get("number")
                if not isinstance(raw_num, int):
                    return

                if is_loop_marker_present(body) or "<!-- rag-eval-gate -->" in body:
                    _log(
                        f"Skipping PR #{raw_num} {item_id} due to empty/author-reply/LGTM/eval-gate marker."
                    )
                    return

                dedup_key = f"{args.repo}#pr{raw_num}:{item_id}"
                if not dedup.mark_if_new(dedup_key):
                    _log(f"Duplicate feedback event skipped for {dedup_key}.")
                    return

                threading.Thread(
                    target=_process_feedback_async,
                    args=(raw_num, event_label, comment_url, location_hint, body, pr_obj),
                    daemon=True,
                ).start()
                return

            # Direction 4: CI Failure -> Author Auto-Heal
            if event_type == "workflow_run":
                action = str(payload.get("action") or "").strip().lower()
                run_obj = payload.get("workflow_run") or {}
                conclusion = str(run_obj.get("conclusion") or "").strip().lower()
                head_branch = str(run_obj.get("head_branch") or "")
                run_id = run_obj.get("id")
                if (
                    action != "completed"
                    or conclusion not in {"failure", "timed_out"}
                    or head_branch in {"", "main", "master"}
                    or not isinstance(run_id, int)
                ):
                    return
                dedup_key = f"{args.repo}#workflow_run:{run_id}"
                if not dedup.mark_if_new(dedup_key):
                    return
                threading.Thread(
                    target=_process_ci_failure_async,
                    args=(run_obj,),
                    daemon=True,
                ).start()
                return

            # Direction 5: Issue labeled `agent-ready` -> Fresh Author Session
            if event_type == "issues" and args.issue_label.strip():
                action = str(payload.get("action") or "").strip().lower()
                if action != "labeled":
                    return
                label_name = str((payload.get("label") or {}).get("name") or "").strip().lower()
                if label_name != args.issue_label.strip().lower():
                    return
                issue = payload.get("issue") or {}
                if "pull_request" in issue or str(issue.get("state") or "open").lower() != "open":
                    return
                issue_num = issue.get("number")
                if not isinstance(issue_num, int):
                    return
                dedup_key = f"{args.repo}#issue{issue_num}:labeled:{label_name}"
                if not dedup.mark_if_new(dedup_key):
                    return
                issue_title = str(issue.get("title") or f"Issue #{issue_num}")
                prompt = _build_issue_dispatch_prompt(args.repo, issue, args.workspace)
                threading.Thread(
                    target=_dispatch_to_agent,
                    kwargs={
                        "conversation_id": "",
                        "title": f"Implement Issue #{issue_num}: {issue_title[:55]}",
                        "prompt": prompt,
                        "allow_fallback_new_conversation": True,
                        "project_id": args.project_id,
                        "tags": ["issue-task", f"issue-{issue_num}"],
                        "dry_run": args.dry_run,
                    },
                    daemon=True,
                ).start()
                return

            _log(f"Ignoring event type '{event_type}' (delivery={delivery_id}).")

    server = ThreadingHTTPServer(("127.0.0.1", 0), WebhookHandler)
    port = server.server_address[1]
    local_url = f"http://127.0.0.1:{port}/webhook"

    server_thread = threading.Thread(target=server.serve_forever, daemon=True)
    server_thread.start()

    _cleanup_stale_cli_webhooks(gh_bin, args.repo)
    forward_cmd = [
        gh_bin,
        "webhook",
        "forward",
        f"--events={_FORWARDED_EVENTS}",
        f"--repo={args.repo}",
        f"--url={local_url}",
        f"--secret={webhook_secret}",
    ]
    _log(
        f"Starting bidirectional GitHub webhook router for repo={args.repo} -> {local_url} "
        f"(events={_FORWARDED_EVENTS}, reviewer_mode={args.reviewer_mode}, "
        f"issue_label={args.issue_label or '<disabled>'}, "
        f"pr_actions={sorted(allowed_actions)})"
    )

    child = subprocess.Popen(forward_cmd, env=_utf8_env())
    shutting_down = threading.Event()

    def _handle_signal(signum: int, _frame: Any) -> None:
        _log(f"Received signal {signum}; shutting down webhook forwarder...")
        shutting_down.set()
        if child.poll() is None:
            child.terminate()
        server.shutdown()

    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)

    try:
        while not shutting_down.is_set():
            if args.exit_after_ping and ping_received.is_set():
                _log("Smoke-test ping verified; exiting cleanly.")
                shutting_down.set()
                break
            ret = child.poll()
            if ret is not None:
                _log(f"gh webhook forward exited with code {ret}.")
                return ret if ret != 0 else 1
            time.sleep(0.5)
    finally:
        if child.poll() is None:
            child.terminate()
            try:
                child.wait(timeout=5)
            except subprocess.TimeoutExpired:
                child.kill()
        server.shutdown()
        server.server_close()
        _cleanup_stale_cli_webhooks(gh_bin, args.repo)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
