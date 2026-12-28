"""Cross-platform advisory file lock & atomic JSON updater (stdlib-only).

Shared between `.agents/scripts/record_pr_session.py` and
`.agents/sidecar/pr_webhook_listener.py` so concurrent Antigravity hook
invocations and webhook deliveries never overwrite each other's updates to
`pr_owners.json`.
"""

from __future__ import annotations

import contextlib
import json
import os
import sys
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any


@contextlib.contextmanager
def file_lock(lock_path: Path, timeout_seconds: float = 5.0) -> Iterator[None]:
    """Acquire an exclusive advisory lock on ``lock_path`` across processes."""
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    deadline = time.monotonic() + max(timeout_seconds, 0.1)
    fh = lock_path.open("a+b")
    locked = False
    try:
        while True:
            try:
                if sys.platform == "win32":
                    import msvcrt

                    fh.seek(0)
                    msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl

                    fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                locked = True
                break
            except OSError:
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"Timed out acquiring lock {lock_path}") from None
                time.sleep(0.05)
        yield
    finally:
        if locked:
            try:
                if sys.platform == "win32":
                    import msvcrt

                    fh.seek(0)
                    msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
                else:
                    import fcntl

                    fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
            except OSError:
                pass
        fh.close()


def default_pr_owners_state() -> dict[str, Any]:
    return {"branches": {}, "prs": {}, "recent_actor_actions": []}


def load_json_state(path: Path) -> dict[str, Any]:
    if path.exists():
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                return raw
        except Exception:
            pass
    return default_pr_owners_state()


def atomic_write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".tmp.{os.getpid()}.{time.monotonic_ns()}")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    tmp.replace(path)


def locked_json_update(
    path: Path,
    mutator: Callable[[dict[str, Any]], bool],
    *,
    timeout_seconds: float = 5.0,
) -> dict[str, Any]:
    """Read, mutate, and atomically write ``path`` while holding an exclusive sidecar lock.

    ``mutator(state)`` mutates ``state`` in place and returns ``True`` if the
    file should be persisted.
    """
    lock_path = path.with_suffix(f"{path.suffix}.lock")
    with file_lock(lock_path, timeout_seconds=timeout_seconds):
        state = load_json_state(path)
        changed = mutator(state)
        if changed:
            atomic_write_json(path, state)
        return state
