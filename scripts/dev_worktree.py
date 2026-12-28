"""Standardized git worktree manager and agentic dev environment doctor for RAG_DEMO."""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

from rich.console import Console
from rich.table import Table

_SLUG_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
_AGENTS_MD_BUDGET_BYTES = 24_000


@dataclass
class WorktreeInfo:
    path: str
    head: str
    branch: str
    is_main: bool
    dirty_count: int
    size_mb: float
    pr_state: str = "UNKNOWN"
    merged_into_main: bool = False


def _run(
    cmd: list[str],
    *,
    cwd: Path | None = None,
    env: dict[str, str] | None = None,
    check: bool = False,
    timeout: int = 30,
) -> subprocess.CompletedProcess[str]:
    merged_env = os.environ.copy()
    merged_env["PYTHONUTF8"] = "1"
    if env:
        merged_env.update(env)
    return subprocess.run(
        cmd,
        cwd=str(cwd) if cwd else None,
        env=merged_env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
        check=check,
    )


def find_main_repo_root(start: Path | None = None) -> Path:
    """Resolve the primary repository root even when invoked from inside a linked worktree."""
    cwd = (start or Path.cwd()).resolve()
    res = _run(["git", "rev-parse", "--git-common-dir"], cwd=cwd)
    if res.returncode == 0 and res.stdout.strip():
        common = Path(res.stdout.strip())
        if not common.is_absolute():
            common = (cwd / common).resolve()
        if common.name == ".git":
            return common.parent
    res_top = _run(["git", "rev-parse", "--show-toplevel"], cwd=cwd)
    if res_top.returncode == 0 and res_top.stdout.strip():
        return Path(res_top.stdout.strip()).resolve()
    return cwd


def parse_worktree_porcelain(raw: str) -> list[dict[str, str]]:
    """Parse `git worktree list --porcelain` output into structured dicts."""
    entries: list[dict[str, str]] = []
    current: dict[str, str] = {}
    for line in raw.splitlines():
        s = line.strip()
        if not s:
            if current:
                entries.append(current)
                current = {}
            continue
        if " " in s:
            key, val = s.split(" ", 1)
            current[key] = val.strip()
        else:
            current[s] = "true"
    if current:
        entries.append(current)
    return entries


def _dir_size_mb(root: Path) -> float:
    total = 0
    if not root.exists():
        return 0.0
    for item in root.rglob("*"):
        try:
            if item.is_file() and not item.is_symlink():
                total += item.stat().st_size
        except OSError:
            continue
    return round(total / (1024 * 1024), 1)


def _dirty_file_count(wt_path: Path) -> int:
    if not wt_path.exists():
        return -1
    res = _run(["git", "-C", str(wt_path), "status", "--porcelain"])
    if res.returncode != 0:
        return -1
    return sum(1 for line in res.stdout.splitlines() if line.strip())


def _fetch_pr_states(repo_root: Path) -> dict[str, str]:
    """Return mapping of headRefName -> PR state (OPEN/MERGED/CLOSED) using gh CLI."""
    if not shutil.which("gh"):
        return {}
    res = _run(
        ["gh", "pr", "list", "--state", "all", "--limit", "50", "--json", "headRefName,state"],
        cwd=repo_root,
        timeout=15,
    )
    if res.returncode != 0:
        return {}
    try:
        items = json.loads(res.stdout)
    except json.JSONDecodeError:
        return {}
    mapping: dict[str, str] = {}
    if isinstance(items, list):
        for item in items:
            if not isinstance(item, dict):
                continue
            branch = str(item.get("headRefName") or "")
            state = str(item.get("state") or "")
            if branch and branch not in mapping:
                mapping[branch] = state
    return mapping


def _merged_local_branches(repo_root: Path) -> set[str]:
    merged: set[str] = set()
    for target in ("origin/main", "main"):
        res = _run(
            ["git", "branch", "--merged", target, "--format=%(refname:short)"], cwd=repo_root
        )
        if res.returncode == 0:
            for line in res.stdout.splitlines():
                name = line.strip()
                if name and name != "main":
                    merged.add(name)
    return merged


def list_worktrees(repo_root: Path, *, compute_sizes: bool = True) -> list[WorktreeInfo]:
    res = _run(["git", "worktree", "list", "--porcelain"], cwd=repo_root, check=True)
    raw_entries = parse_worktree_porcelain(res.stdout)
    pr_states = _fetch_pr_states(repo_root)
    merged_branches = _merged_local_branches(repo_root)
    main_head = _run(["git", "rev-parse", "main"], cwd=repo_root).stdout.strip()

    infos: list[WorktreeInfo] = []
    for entry in raw_entries:
        wt_str = entry.get("worktree", "")
        if not wt_str:
            continue
        wt_path = Path(wt_str).resolve()
        full_head = entry.get("HEAD", "").strip()
        branch_ref = entry.get("branch", "")
        branch = branch_ref.removeprefix("refs/heads/") if branch_ref else "(detached)"
        is_main = wt_path == repo_root.resolve()
        pr_state = pr_states.get(branch, "NONE" if not is_main else "MAIN")
        # Avoid falsely marking a newly branched 0-commit worktree (HEAD == main, no PR) as stale
        is_newly_branched = (
            (not is_main) and pr_state == "NONE" and bool(main_head) and full_head == main_head
        )
        is_merged = (pr_state == "MERGED") or (branch in merged_branches and not is_newly_branched)
        infos.append(
            WorktreeInfo(
                path=str(wt_path),
                head=full_head[:7],
                branch=branch,
                is_main=is_main,
                dirty_count=_dirty_file_count(wt_path),
                size_mb=_dir_size_mb(wt_path) if (compute_sizes and not is_main) else 0.0,
                pr_state=pr_state,
                merged_into_main=is_merged,
            )
        )
    return infos


def cmd_create(args: argparse.Namespace, repo_root: Path, console: Console) -> int:
    slug = args.slug.strip()
    if not _SLUG_RE.match(slug):
        console.print(f"[red]Invalid worktree slug '{slug}'. Use letters, digits, ., _, -.[/red]")
        return 2

    branch = args.branch or f"feat/{slug}"
    wt_dir = repo_root / ".worktrees" / slug
    if wt_dir.exists():
        console.print(f"[red]Worktree directory already exists: {wt_dir}[/red]")
        return 1

    wt_dir.parent.mkdir(parents=True, exist_ok=True)
    res = _run(["git", "worktree", "add", str(wt_dir), "-b", branch, args.base], cwd=repo_root)
    if res.returncode != 0:
        console.print(f"[red]git worktree add failed:[/red]\n{res.stderr.strip()}")
        return res.returncode

    console.print(f"[green]Created worktree[/green] {wt_dir} on branch [bold]{branch}[/bold]")

    if args.copy_env:
        src_env = repo_root / ".env"
        if src_env.exists():
            shutil.copy2(src_env, wt_dir / ".env")
            console.print("[cyan]Copied .env into worktree (gitignored).[/cyan]")
        else:
            console.print("[yellow]Warning: --copy-env requested but main .env not found.[/yellow]")

    if not args.no_sync:
        console.print("Running `uv sync --locked` with UV_LINK_MODE=hardlink ...")
        sync_res = _run(
            ["uv", "sync", "--locked"],
            cwd=wt_dir,
            env={"UV_LINK_MODE": "hardlink"},
            timeout=300,
        )
        if sync_res.returncode != 0:
            console.print(f"[red]uv sync failed:[/red]\n{sync_res.stderr.strip()}")
            return sync_res.returncode
        console.print("[green]Worktree virtual environment ready.[/green]")

    console.print(
        f"[dim]Tip: Pass --raw-dir {repo_root / 'data' / 'raw'} to scripts/run_ingest.py "
        "to reuse the main corpus without re-downloading.[/dim]"
    )
    return 0


def cmd_list(args: argparse.Namespace, repo_root: Path, console: Console) -> int:
    infos = list_worktrees(repo_root, compute_sizes=not args.no_size)
    if args.json:
        console.print(json.dumps([asdict(i) for i in infos], indent=2))
        return 0

    table = Table(title=f"Git Worktrees ({repo_root})")
    table.add_column("Branch", style="bold")
    table.add_column("Path")
    table.add_column("HEAD")
    table.add_column("Dirty")
    table.add_column("PR State")
    table.add_column("Size (MB)", justify="right")

    for info in infos:
        size_str = "-" if info.is_main or args.no_size else f"{info.size_mb:.1f}"
        dirty_str = str(info.dirty_count) if info.dirty_count >= 0 else "?"
        table.add_row(info.branch, info.path, info.head, dirty_str, info.pr_state, size_str)

    console.print(table)
    return 0


def _is_managed_worktree_path(wt_path: Path, repo_root: Path) -> bool:
    wt_resolved = wt_path.resolve()
    root_resolved = repo_root.resolve()
    if wt_resolved == root_resolved:
        return False
    managed_root = (root_resolved / ".worktrees").resolve()
    try:
        wt_resolved.relative_to(managed_root)
        return True
    except ValueError:
        return wt_resolved.parent == root_resolved.parent and wt_resolved.name.startswith(
            f"{root_resolved.name}-"
        )


def cmd_prune(args: argparse.Namespace, repo_root: Path, console: Console) -> int:
    infos = list_worktrees(repo_root, compute_sizes=False)
    removed = 0
    skipped = 0

    for info in infos:
        if info.is_main:
            continue
        wt_path = Path(info.path)
        if not _is_managed_worktree_path(wt_path, repo_root):
            continue
        if not args.include_unmerged and not info.merged_into_main:
            continue
        if info.dirty_count != 0:
            console.print(
                f"[yellow]Skipping dirty worktree[/yellow] {wt_path} "
                f"(branch={info.branch}, dirty={info.dirty_count})"
            )
            skipped += 1
            continue

        if args.dry_run:
            console.print(f"[cyan][DRY-RUN][/cyan] Would remove {wt_path} and branch {info.branch}")
            removed += 1
            continue

        rm_res = _run(["git", "worktree", "remove", str(wt_path)], cwd=repo_root, timeout=120)
        if rm_res.returncode != 0:
            console.print(
                f"[red]Failed removing {wt_path}[/red]: {rm_res.stderr.strip()}\n"
                "[yellow]Hint: On Windows, close open Python/Qdrant/SQLite processes holding "
                "locks in this worktree and retry.[/yellow]"
            )
            skipped += 1
            continue

        console.print(f"[green]Removed worktree[/green] {wt_path}")
        if info.branch and info.branch not in {"main", "master", "(detached)"}:
            br_res = _run(["git", "branch", "-D", info.branch], cwd=repo_root)
            if br_res.returncode == 0:
                console.print(f"[green]Deleted local branch[/green] {info.branch}")
        removed += 1

    if not args.dry_run:
        _run(["git", "worktree", "prune"], cwd=repo_root)
        if not args.skip_main_pull:
            _run(["git", "fetch", "--prune", "origin"], cwd=repo_root, timeout=60)
            main_branch = _run(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=repo_root)
            if main_branch.stdout.strip() == "main" and _dirty_file_count(repo_root) == 0:
                pull_res = _run(["git", "pull", "--ff-only", "origin", "main"], cwd=repo_root)
                if pull_res.returncode == 0:
                    console.print("[green]Fast-forwarded local main to origin/main.[/green]")

    console.print(f"Summary: removed={removed}, skipped={skipped}")
    return 0


def cmd_doctor(repo_root: Path, console: Console) -> int:
    checks: list[tuple[str, str, str]] = []
    failed = False

    # Inspect the active checkout (current worktree if run inside one, else main repo root)
    top_res = _run(["git", "rev-parse", "--show-toplevel"], cwd=Path.cwd())
    active_root = Path(top_res.stdout.strip()).resolve() if top_res.returncode == 0 else repo_root

    # 1. AGENTS.md size budget
    agents_md = active_root / "AGENTS.md"
    if agents_md.exists():
        size = agents_md.stat().st_size
        ok = size < _AGENTS_MD_BUDGET_BYTES
        checks.append(
            (
                "AGENTS.md budget",
                "PASS" if ok else "FAIL",
                f"{size:,} / {_AGENTS_MD_BUDGET_BYTES:,} bytes",
            )
        )
        failed = failed or (not ok)
    else:
        checks.append(("AGENTS.md budget", "FAIL", "AGENTS.md missing"))
        failed = True

    # 2. Pre-commit hook installed
    hook_file = repo_root / ".git" / "hooks" / "pre-commit"
    hook_ok = hook_file.exists()
    checks.append(
        (
            "git pre-commit hook",
            "PASS" if hook_ok else "WARN",
            str(hook_file) if hook_ok else "Run `uv run pre-commit install`",
        )
    )

    # 3. Stale merged worktrees
    infos = list_worktrees(repo_root, compute_sizes=False)
    stale = [i for i in infos if (not i.is_main and i.merged_into_main)]
    checks.append(
        (
            "Merged worktrees",
            "PASS" if not stale else "WARN",
            "0 stale" if not stale else f"{len(stale)} stale (run `dev_worktree.py prune`)",
        )
    )

    # 4. Sidecar sync status
    sync_script = active_root / ".agents" / "sidecar" / "sync_sidecar.py"
    if sync_script.exists():
        sync_res = _run([sys.executable, str(sync_script), "--check"], cwd=active_root)
        checks.append(
            (
                "PR webhook sidecar",
                "PASS" if sync_res.returncode == 0 else "WARN",
                sync_res.stdout.strip() or sync_res.stderr.strip() or "checked",
            )
        )

    # 5. GitHub delete_branch_on_merge
    if shutil.which("gh"):
        gh_res = _run(
            ["gh", "api", "repos/KaFaiLi/RAG_DEMO", "--jq", ".delete_branch_on_merge"],
            cwd=repo_root,
            timeout=15,
        )
        if gh_res.returncode == 0:
            val = gh_res.stdout.strip()
            checks.append(
                ("GitHub delete_branch_on_merge", "PASS" if val == "true" else "WARN", val)
            )

    table = Table(title="Agentic Dev Infrastructure Doctor")
    table.add_column("Check", style="bold")
    table.add_column("Status")
    table.add_column("Details")
    for name, status, detail in checks:
        color = {"PASS": "green", "WARN": "yellow", "FAIL": "red"}.get(status, "white")
        table.add_row(name, f"[{color}]{status}[/{color}]", detail)
    console.print(table)
    return 1 if failed else 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Standardized git worktree & dev infra manager.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_create = sub.add_parser("create", help="Create a new .worktrees/<slug> worktree")
    p_create.add_argument("slug", help="Worktree directory slug under .worktrees/")
    p_create.add_argument("--branch", default=None, help="Branch name (default: feat/<slug>)")
    p_create.add_argument("--base", default="main", help="Base ref (default: main)")
    p_create.add_argument("--copy-env", action="store_true", help="Copy .env into the new worktree")
    p_create.add_argument("--no-sync", action="store_true", help="Skip `uv sync --locked`")

    p_list = sub.add_parser("list", help="List all worktrees with status and disk usage")
    p_list.add_argument("--json", action="store_true", help="Output JSON")
    p_list.add_argument("--no-size", action="store_true", help="Skip disk size scan")

    p_prune = sub.add_parser("prune", help="Remove clean merged worktrees and local branches")
    p_prune.add_argument("--dry-run", action="store_true", help="Preview without deleting")
    p_prune.add_argument(
        "--include-unmerged",
        action="store_true",
        help="Also remove clean unmerged worktrees",
    )
    p_prune.add_argument(
        "--skip-main-pull",
        action="store_true",
        help="Do not fast-forward local main after pruning",
    )

    sub.add_parser("doctor", help="Audit agentic dev infrastructure health")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    repo_root = find_main_repo_root()
    console = Console(width=140)

    if args.command == "create":
        return cmd_create(args, repo_root, console)
    if args.command == "list":
        return cmd_list(args, repo_root, console)
    if args.command == "prune":
        return cmd_prune(args, repo_root, console)
    if args.command == "doctor":
        return cmd_doctor(repo_root, console)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
