"""Cross-platform non-blocking ingestion mutex preventing concurrent index mutations."""

from __future__ import annotations

import contextlib
import logging
import os
import sys
import threading
import time
from pathlib import Path
from types import TracebackType
from typing import IO

logger = logging.getLogger(__name__)

_PROCESS_LOCKS_GUARD = threading.Lock()
_PROCESS_LOCKS: dict[Path, threading.Lock] = {}


class IngestionLockError(RuntimeError):
    """Raised when another ingestion process/thread already holds the index write lock."""


def _get_process_lock(resolved: Path) -> threading.Lock:
    with _PROCESS_LOCKS_GUARD:
        lock = _PROCESS_LOCKS.get(resolved)
        if lock is None:
            lock = threading.Lock()
            _PROCESS_LOCKS[resolved] = lock
        return lock


def _try_os_lock(fh: IO[bytes]) -> bool:
    if sys.platform == "win32":
        import msvcrt

        try:
            fh.seek(0)
            msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
            return True
        except OSError:
            return False
    else:
        import fcntl

        try:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            return True
        except OSError:
            return False


def _release_os_lock(fh: IO[bytes]) -> None:
    if sys.platform == "win32":
        import msvcrt

        with contextlib.suppress(OSError):
            fh.seek(0)
            msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
    else:
        import fcntl

        with contextlib.suppress(OSError):
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)


class IngestionLock:
    """Process- and thread-safe advisory file lock guarding offline index writes.

    Releases automatically on context exit or OS process termination (crash / SIGKILL).
    """

    def __init__(self, lock_path: str | Path, timeout_seconds: float = 0.0) -> None:
        self.lock_path = Path(lock_path)
        self.timeout_seconds = max(0.0, float(timeout_seconds))
        self._proc_lock: threading.Lock | None = None
        self._fh: IO[bytes] | None = None

    def acquire(self) -> None:
        self.lock_path.parent.mkdir(parents=True, exist_ok=True)
        resolved = self.lock_path.resolve()
        proc_lock = _get_process_lock(resolved)
        deadline = time.monotonic() + self.timeout_seconds

        while True:
            if proc_lock.acquire(blocking=False):
                fh: IO[bytes] | None = None
                try:
                    fh = resolved.open("a+b")
                    fh.seek(0, os.SEEK_END)
                    if fh.tell() == 0:
                        fh.write(b"0")
                        fh.flush()
                    if _try_os_lock(fh):
                        self._proc_lock = proc_lock
                        self._fh = fh
                        return
                except Exception:
                    if fh is not None:
                        with contextlib.suppress(OSError):
                            fh.close()
                    proc_lock.release()
                    raise
                with contextlib.suppress(OSError):
                    fh.close()
                proc_lock.release()

            if time.monotonic() >= deadline:
                raise IngestionLockError(
                    f"Another ingestion run currently holds the index lock at '{resolved}'. "
                    "Wait for it to finish before starting another ingest."
                )
            time.sleep(0.05)

    def release(self) -> None:
        fh = self._fh
        proc_lock = self._proc_lock
        self._fh = None
        self._proc_lock = None
        if fh is not None:
            try:
                _release_os_lock(fh)
            finally:
                with contextlib.suppress(OSError):
                    fh.close()
        if proc_lock is not None:
            proc_lock.release()

    def __enter__(self) -> IngestionLock:
        self.acquire()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.release()
