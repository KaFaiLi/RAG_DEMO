"""Deploy or audit the version-controlled PR webhook sidecar in ~/.gemini/config/sidecars/."""

from __future__ import annotations

import argparse
import hashlib
import shutil
import sys
from pathlib import Path

_SIDECAR_NAME = "rag-demo-pr-trigger"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _default_target_dir() -> Path:
    return Path.home() / ".gemini" / "config" / "sidecars" / _SIDECAR_NAME


def _render_sidecar_json(
    template_path: Path,
    *,
    python_exe: str,
    listener_path: Path,
    workspace_path: Path,
) -> str:
    raw = template_path.read_text(encoding="utf-8")
    return (
        raw.replace("__PYTHON_EXE__", python_exe.replace("\\", "\\\\"))
        .replace("__LISTENER_PATH__", str(listener_path).replace("\\", "\\\\"))
        .replace("__WORKSPACE_PATH__", str(workspace_path).replace("\\", "/"))
    )


def _find_system_python() -> str:
    for candidate in (Path(r"C:\Python313\python.exe"), Path(r"C:\Python312\python.exe")):
        if candidate.exists():
            return str(candidate)
    return shutil.which("python") or sys.executable


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Sync repo sidecar files to Antigravity config.")
    parser.add_argument(
        "--target-dir",
        type=Path,
        default=_default_target_dir(),
        help="Destination sidecar directory",
    )
    parser.add_argument(
        "--workspace",
        type=Path,
        default=Path("P:/Alan/Github/RAG_DEMO"),
        help="Primary repository workspace path written into sidecar.json",
    )
    parser.add_argument(
        "--python-exe",
        default="",
        help="Python executable for sidecar.json (defaults to system python)",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Check whether deployed sidecar matches repo source (exits 1 if out of sync)",
    )
    args = parser.parse_args(argv)

    src_dir = Path(__file__).resolve().parent
    scripts_dir = src_dir.parent / "scripts"
    target_dir: Path = args.target_dir

    files_to_sync = [
        (src_dir / "pr_webhook_listener.py", target_dir / "pr_webhook_listener.py"),
        (scripts_dir / "_state_lock.py", target_dir / "_state_lock.py"),
    ]
    template_path = src_dir / "sidecar.json.template"
    rendered_json = _render_sidecar_json(
        template_path,
        python_exe=args.python_exe or _find_system_python(),
        listener_path=target_dir / "pr_webhook_listener.py",
        workspace_path=args.workspace,
    )
    target_json = target_dir / "sidecar.json"

    if args.check:
        drifts: list[str] = []
        for src, dst in files_to_sync:
            if not dst.exists() or _sha256(src) != _sha256(dst):
                drifts.append(dst.name)
        if not target_json.exists() or target_json.read_text(encoding="utf-8") != rendered_json:
            drifts.append("sidecar.json")
        if drifts:
            print(
                f"Out of sync: {', '.join(drifts)} (run `python .agents/sidecar/sync_sidecar.py`)"
            )
            return 1
        print(f"In sync with {target_dir}")
        return 0

    target_dir.mkdir(parents=True, exist_ok=True)
    for src, dst in files_to_sync:
        shutil.copy2(src, dst)
    target_json.write_text(rendered_json, encoding="utf-8")
    print(f"Synced sidecar files to {target_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
