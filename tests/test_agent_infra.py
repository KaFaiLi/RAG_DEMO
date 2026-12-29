"""Offline unit tests for agentic dev infrastructure, hooks, sidecar, eval-diff & doc drift."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import threading
from pathlib import Path
from types import ModuleType
from typing import Any

import yaml
from pydantic import BaseModel
from scripts.dev_worktree import _is_managed_worktree_path, parse_worktree_porcelain
from scripts.eval_diff import compare_eval_reports, format_eval_diff_markdown
from src.config import PROJECT_ROOT, AppConfig


def _load_module(name: str, path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None
    assert spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _git(repo_dir: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", "-C", str(repo_dir), *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=True,
    )


def _init_temp_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-b", "main")
    _git(repo, "config", "user.email", "agent@example.com")
    _git(repo, "config", "user.name", "Agent Test")
    (repo / "README.md").write_text("# Test Repo\n", encoding="utf-8")
    _git(repo, "add", "README.md")
    _git(repo, "commit", "-m", "init")
    return repo


# ---------------------------------------------------------------------------
# 1. Shared state lock & PR session hook
# ---------------------------------------------------------------------------


def test_state_lock_concurrent_updates(tmp_path: Path) -> None:
    lock_mod = _load_module(
        "_state_lock_test", PROJECT_ROOT / ".agents" / "scripts" / "_state_lock.py"
    )
    state_path = tmp_path / "pr_owners.json"

    def _worker(idx: int) -> None:
        def _mut(state: dict[str, Any]) -> bool:
            state.setdefault("branches", {})[f"feat/worker-{idx}"] = {"idx": idx}
            return True

        lock_mod.locked_json_update(state_path, _mut)

    threads = [threading.Thread(target=_worker, args=(i,)) for i in range(12)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    final = lock_mod.load_json_state(state_path)
    assert len(final["branches"]) == 12


def test_record_pr_session_tracks_and_prunes_worktree(tmp_path: Path) -> None:
    rec_mod = _load_module(
        "record_pr_session_test",
        PROJECT_ROOT / ".agents" / "scripts" / "record_pr_session.py",
    )
    state_path = tmp_path / "pr_owners.json"
    wt_dir = tmp_path / ".worktrees" / "my-feat"
    wt_dir.mkdir(parents=True)

    payload_add = {
        "conversationId": "11111111-2222-3333-4444-555555555555",
        "cwd": str(tmp_path),
        "toolCall": {
            "name": "run_command",
            "args": {
                "CommandLine": (f"git worktree add {wt_dir} -b feat/my-feat main; cd {wt_dir}")
            },
        },
    }
    assert rec_mod.process_hook_payload(payload_add, state_path=state_path) is True
    data = json.loads(state_path.read_text(encoding="utf-8"))
    assert data["branches"]["feat/my-feat"]["conversation_id"] == (
        "11111111-2222-3333-4444-555555555555"
    )

    payload_review = {
        "conversationId": "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee",
        "cwd": str(tmp_path),
        "toolCall": {
            "name": "run_command",
            "args": {"CommandLine": "gh pr review 42 --comment --body-file review.md"},
        },
    }
    assert rec_mod.process_hook_payload(payload_review, state_path=state_path) is True
    data = json.loads(state_path.read_text(encoding="utf-8"))
    assert any(a["pr"] == 42 and a["kind"] == "review" for a in data["recent_actor_actions"])

    payload_rm = {
        "conversationId": "11111111-2222-3333-4444-555555555555",
        "cwd": str(tmp_path),
        "toolCall": {
            "name": "run_command",
            "args": {"CommandLine": f"git worktree remove {wt_dir}"},
        },
    }
    assert rec_mod.process_hook_payload(payload_rm, state_path=state_path) is True
    data = json.loads(state_path.read_text(encoding="utf-8"))
    assert "feat/my-feat" not in data["branches"]


# ---------------------------------------------------------------------------
# 2. PreToolUse git hygiene guard & PostToolUse python edit lint
# ---------------------------------------------------------------------------


def test_git_hygiene_guard_blocks_secrets_and_prompts_on_main(tmp_path: Path) -> None:
    guard = _load_module(
        "git_hygiene_guard_test",
        PROJECT_ROOT / ".agents" / "scripts" / "git_hygiene_guard.py",
    )

    def _call(cmd: str, cwd: Path) -> dict[str, Any]:
        res: dict[str, Any] = guard.evaluate_hook_payload(
            {
                "cwd": str(cwd),
                "toolCall": {"name": "run_command", "args": {"CommandLine": cmd}},
            }
        )
        return res

    assert _call("git add .env", tmp_path)["decision"] == "deny"
    assert _call("git add data/qdrant_storage/meta.json", tmp_path)["decision"] == "deny"
    assert _call("git add data/parent_store.db-wal", tmp_path)["decision"] == "deny"
    assert _call("git add data/raw/pdf/10k.pdf", tmp_path)["decision"] == "deny"
    assert _call("git add data/raw/manifest.json", tmp_path) == {}
    assert _call("uv run pytest", tmp_path) == {}

    # Real temp repo check: commit on main touching src/ -> ask; on feature branch -> allow
    repo = _init_temp_repo(tmp_path)
    (repo / "src").mkdir()
    (repo / "src" / "sample.py").write_text("x = 1\n", encoding="utf-8")
    _git(repo, "add", "src/sample.py")
    assert _call('git commit -m "direct edit"', repo)["decision"] == "ask"

    _git(repo, "checkout", "-b", "feat/safe-branch")
    assert _call('git commit -m "worktree edit"', repo) == {}


def test_python_edit_lint_clean_and_dirty(tmp_path: Path) -> None:
    lint_mod = _load_module(
        "python_edit_lint_test",
        PROJECT_ROOT / ".agents" / "scripts" / "python_edit_lint.py",
    )
    clean_py = tmp_path / "clean.py"
    clean_py.write_text(
        '"""Clean."""\n\nfrom __future__ import annotations\n\nX: int = 1\n', encoding="utf-8"
    )
    res_clean = lint_mod.evaluate_hook_payload(
        {"toolCall": {"name": "write_file", "args": {"Path": str(clean_py)}}}
    )
    assert res_clean == {}

    dirty_py = tmp_path / "dirty.py"
    dirty_py.write_text("import os\n\nx = 1\n", encoding="utf-8")
    res_dirty = lint_mod.evaluate_hook_payload(
        {"toolCall": {"name": "edit_file", "args": {"Path": str(dirty_py)}}}
    )
    assert "overwriteResult" in res_dirty
    assert "F401" in res_dirty["overwriteResult"]

    md_file = tmp_path / "note.md"
    md_file.write_text("# Hello\n", encoding="utf-8")
    assert (
        lint_mod.evaluate_hook_payload(
            {"toolCall": {"name": "write_file", "args": {"Path": str(md_file)}}}
        )
        == {}
    )


# ---------------------------------------------------------------------------
# 3. Webhook sidecar: loop markers, per-PR sessions, post-merge reaper & prompts
# ---------------------------------------------------------------------------


def test_sidecar_loop_markers_and_worktree_path_safety(tmp_path: Path) -> None:
    sidecar = _load_module(
        "pr_webhook_listener_test",
        PROJECT_ROOT / ".agents" / "sidecar" / "pr_webhook_listener.py",
    )
    assert sidecar.is_loop_marker_present("") is True
    assert sidecar.is_loop_marker_present("Fixed!\n<!-- agy-author-reply -->\n") is True
    assert sidecar.is_loop_marker_present("Looks great\n<!-- agy-lgtm -->\n") is True
    assert sidecar.is_loop_marker_present("LGTM! Merging now.") is True
    assert sidecar.is_loop_marker_present("Please add a test for edge case X.") is False

    ws = tmp_path / "RAG_DEMO"
    ws.mkdir()
    assert sidecar.is_safe_worktree_path(ws / ".worktrees" / "feat-a", ws) is True
    assert sidecar.is_safe_worktree_path(tmp_path / "RAG_DEMO-feat-a", ws) is True
    assert sidecar.is_safe_worktree_path(ws, ws) is False
    assert sidecar.is_safe_worktree_path(tmp_path / "other_project", ws) is False


def test_sidecar_reap_merged_pr_worktree_clean_and_dirty(tmp_path: Path) -> None:
    sidecar = _load_module(
        "pr_webhook_listener_reap_test",
        PROJECT_ROOT / ".agents" / "sidecar" / "pr_webhook_listener.py",
    )
    repo = _init_temp_repo(tmp_path)
    owners_path = tmp_path / "pr_owners.json"
    wt_dir = repo / ".worktrees" / "feat-reap"
    _git(repo, "worktree", "add", str(wt_dir), "-b", "feat/reap", "main")

    sidecar._record_owner_from_pr_payload(
        owners_path,
        pr_num=99,
        head_ref="feat/reap",
        session_id="11111111-2222-3333-4444-555555555555",
    )
    sidecar._record_pr_reviewer_session(
        owners_path,
        pr_num=99,
        head_ref="feat/reap",
        reviewer_conversation_id="99999999-2222-3333-4444-555555555555",
    )
    assert (
        sidecar.get_pr_reviewer_session(owners_path, 99) == "99999999-2222-3333-4444-555555555555"
    )

    # Dirty worktree must NOT be deleted
    untracked = wt_dir / "uncommitted.txt"
    untracked.write_text("wip\n", encoding="utf-8")
    dirty_res = sidecar.reap_merged_pr_worktree(repo, owners_path, pr_num=99, head_ref="feat/reap")
    assert dirty_res["status"] == "dirty"
    assert wt_dir.exists()

    # Clean worktree MUST be removed, local branch deleted, and pr_owners pruned
    untracked.unlink()
    clean_res = sidecar.reap_merged_pr_worktree(repo, owners_path, pr_num=99, head_ref="feat/reap")
    assert clean_res["status"] == "removed"
    assert clean_res["branch_deleted"] is True
    assert not wt_dir.exists()
    assert sidecar.get_pr_reviewer_session(owners_path, 99) == ""


def test_sidecar_ci_and_issue_prompt_builders() -> None:
    sidecar = _load_module(
        "pr_webhook_listener_prompts_test",
        PROJECT_ROOT / ".agents" / "sidecar" / "pr_webhook_listener.py",
    )
    ci_prompt = sidecar._build_ci_failure_prompt(
        repo="KaFaiLi/RAG_DEMO",
        pr_num=8,
        workflow_name="CI",
        conclusion="failure",
        head_branch="feat/demo",
        worktree_dir="P:/Alan/Github/RAG_DEMO/.worktrees/demo",
        run_url="https://github.com/KaFaiLi/RAG_DEMO/actions/runs/123",
        failed_logs="FAILED tests/test_graph_rag.py::test_x",
    )
    assert "PR**: #8" in ci_prompt
    assert "FAILED tests/test_graph_rag.py::test_x" in ci_prompt

    issue_prompt = sidecar._build_issue_dispatch_prompt(
        repo="KaFaiLi/RAG_DEMO",
        issue={"number": 15, "title": "Add hybrid cache stats", "body": "Expose hit ratio"},
        workspace_dir="P:/Alan/Github/RAG_DEMO",
    )
    assert "Issue**: #15" in issue_prompt
    assert "Closes #15" in issue_prompt


# ---------------------------------------------------------------------------
# 4. Eval diff & dev_worktree utilities
# ---------------------------------------------------------------------------


def test_eval_diff_pass_and_regression_markdown() -> None:
    baseline = {
        "hybrid_rerank": {
            "hit_rate_at_k": {"HR@1": 1.0, "HR@5": 1.0},
            "recall_at_k": {"R@5": 1.0},
            "mrr": 1.0,
            "ndcg_at_10": 0.985,
            "passage_hit_rate_at_k": {"PHR@5": 1.0},
            "passage_recall_at_k": {"PR@5": 1.0},
            "passage_mrr": 0.95,
            "per_query_metrics": [
                {
                    "query_id": f"q{i}",
                    "hr_at_1": 1.0,
                    "hr_at_5": 1.0,
                    "recall_at_5": 1.0,
                    "mrr": 1.0,
                    "ndcg_at_10": 0.985,
                    "passage_hr_at_5": 1.0,
                    "passage_recall_at_5": 1.0,
                    "passage_mrr": 0.95,
                    "tags": ["microsoft"],
                }
                for i in range(6)
            ],
            "slice_metrics": {
                "microsoft": {
                    "tag": "microsoft",
                    "query_count": 6,
                    "hit_rate_at_5": 1.0,
                    "recall_at_5": 1.0,
                    "mrr": 1.0,
                    "ndcg_at_10": 0.985,
                    "passage_hit_rate_at_5": 1.0,
                    "passage_recall_at_5": 1.0,
                    "passage_mrr": 0.95,
                }
            },
            "bad_case_count": 0,
            "avg_latency_ms": 0.0,
        }
    }
    good = {
        "hybrid_rerank": {
            "hit_rate_at_k": {"HR@1": 1.0, "HR@5": 1.0},
            "recall_at_k": {"R@5": 1.0},
            "mrr": 0.99,
            "ndcg_at_10": 0.980,
            "passage_hit_rate_at_k": {"PHR@5": 1.0},
            "passage_recall_at_k": {"PR@5": 1.0},
            "passage_mrr": 0.95,
            "per_query_metrics": baseline["hybrid_rerank"]["per_query_metrics"],
            "slice_metrics": baseline["hybrid_rerank"]["slice_metrics"],
            "bad_case_count": 0,
            "avg_latency_ms": 4.2,
        }
    }
    res_ok = compare_eval_reports(good, baseline, tolerance=0.02, n_boot=200, seed=42)
    assert res_ok.passed is True
    md_ok = format_eval_diff_markdown(res_ok)
    assert "PASS" in md_ok
    assert "PHR@5 (Δ)" in md_ok
    assert "PR@5 (Δ)" in md_ok
    assert "Paired Bootstrap 95% CIs" in md_ok
    assert "Slice Breakdown" in md_ok

    bad = {
        "hybrid_rerank": {
            "hit_rate_at_k": {"HR@1": 0.8, "HR@5": 0.9},
            "recall_at_k": {"R@5": 0.9},
            "mrr": 0.85,
            "ndcg_at_10": 0.88,
            "passage_hit_rate_at_k": {"PHR@5": 0.75},
            "passage_recall_at_k": {"PR@5": 0.70},
            "passage_mrr": 0.72,
            "per_query_metrics": [
                {
                    "query_id": f"q{i}",
                    "hr_at_1": 0.8,
                    "hr_at_5": 0.9,
                    "recall_at_5": 0.9,
                    "mrr": 0.85,
                    "ndcg_at_10": 0.88,
                    "passage_hr_at_5": 0.75,
                    "passage_recall_at_5": 0.70,
                    "passage_mrr": 0.72,
                    "tags": ["microsoft"],
                }
                for i in range(6)
            ],
            "bad_case_count": 1,
            "avg_latency_ms": 5.1,
        }
    }
    res_fail = compare_eval_reports(
        bad,
        baseline,
        tolerance=0.02,
        n_boot=200,
        seed=42,
        bad_case_details=[
            {
                "query_id": "ci_q08",
                "failure_stage": "pre_rerank_cap_drop",
                "expected_doc_ids": ["hk_bank_cjk_liquidity_brief"],
                "rerank_top10": ["hkma_exchange_fund_q3"],
                "stage_ranks": {"dense": 4, "rrf": 22, "pre_rerank": None, "rerank": None},
            }
        ],
    )
    assert res_fail.passed is False
    assert "HR@5" in res_fail.mode_diffs[0].bootstrap_cis
    assert res_fail.mode_diffs[0].bootstrap_cis["HR@5"].significant is True
    assert any("PHR@5" in reg for reg in res_fail.regressions)
    assert any("PR@5" in reg for reg in res_fail.regressions)
    md = format_eval_diff_markdown(res_fail)
    assert "FAIL" in md
    assert "pre_rerank_cap_drop" in md
    assert "ci_q08" in md
    assert "hkma_exchange_fund_q3" in md
    assert "95% CI:" in md


def test_dev_worktree_porcelain_parser_and_managed_path(tmp_path: Path) -> None:
    sample = (
        "worktree P:/Alan/Github/RAG_DEMO\n"
        "HEAD 12220e0\n"
        "branch refs/heads/main\n\n"
        "worktree P:/Alan/Github/RAG_DEMO/.worktrees/demo\n"
        "HEAD abcdef1\n"
        "branch refs/heads/feat/demo\n"
    )
    entries = parse_worktree_porcelain(sample)
    assert len(entries) == 2
    assert entries[1]["branch"] == "refs/heads/feat/demo"

    root = tmp_path / "RAG_DEMO"
    root.mkdir()
    assert _is_managed_worktree_path(root / ".worktrees" / "demo", root) is True
    assert _is_managed_worktree_path(root, root) is False


# ---------------------------------------------------------------------------
# 5. Architecture, Config & Documentation Drift Guards
# ---------------------------------------------------------------------------


def _assert_yaml_matches_model(
    yaml_obj: dict[str, Any],
    model_cls: type[BaseModel],
    prefix: str = "",
    ignore_missing: set[str] | None = None,
) -> None:
    model_fields = set(model_cls.model_fields.keys()) - (ignore_missing or set())
    yaml_keys = set(yaml_obj.keys())
    extra = yaml_keys - model_fields
    missing = model_fields - yaml_keys
    assert not extra, f"Unknown keys in config.yaml at '{prefix}': {sorted(extra)}"
    assert not missing, f"Missing keys in config.yaml at '{prefix}': {sorted(missing)}"

    for key, val in yaml_obj.items():
        if isinstance(val, dict):
            ann = model_cls.model_fields[key].annotation
            if isinstance(ann, type) and issubclass(ann, BaseModel):
                _assert_yaml_matches_model(val, ann, prefix=f"{prefix}.{key}" if prefix else key)


def test_config_yaml_matches_app_config_schema() -> None:
    raw = yaml.safe_load((PROJECT_ROOT / "config" / "config.yaml").read_text(encoding="utf-8"))
    assert isinstance(raw, dict)
    _assert_yaml_matches_model(raw, AppConfig, ignore_missing={"root_dir"})


def test_agents_md_budget_and_src_coverage() -> None:
    agents_md = PROJECT_ROOT / "AGENTS.md"
    size = agents_md.stat().st_size
    assert size < 24_000, f"AGENTS.md exceeds 24,000 bytes ({size})"
    text = agents_md.read_text(encoding="utf-8")

    src_packages = [
        p.name
        for p in (PROJECT_ROOT / "src").iterdir()
        if p.is_dir() and not p.name.startswith("_") and (p / "__init__.py").exists()
    ]
    for pkg in src_packages:
        assert f"{pkg}/" in text, f"src/{pkg}/ is not documented in AGENTS.md"


def test_hooks_json_and_skills_valid() -> None:
    agents_dir = PROJECT_ROOT / ".agents"
    hooks_cfg = json.loads((agents_dir / "hooks.json").read_text(encoding="utf-8"))
    assert isinstance(hooks_cfg, dict)
    assert hooks_cfg

    for hook_name, spec in hooks_cfg.items():
        assert isinstance(spec, dict), f"Invalid hook spec for {hook_name}"
        for event_name in ("PreToolUse", "PostToolUse"):
            for group in spec.get(event_name, []):
                assert "matcher" in group
                assert "hooks" in group
                for handler in group["hooks"]:
                    cmd = str(handler["command"])
                    parts = cmd.split()
                    if len(parts) >= 2 and parts[1].endswith(".py"):
                        script_path = agents_dir / parts[1]
                        assert script_path.exists(), f"Missing hook script: {script_path}"

    skills_dir = agents_dir / "skills"
    skill_files = sorted(skills_dir.glob("*/SKILL.md"))
    assert len(skill_files) >= 3
    for sf in skill_files:
        raw = sf.read_text(encoding="utf-8")
        assert raw.startswith("---\n"), f"{sf} missing YAML frontmatter"
        fm_raw = raw.split("---\n", 2)[1]
        fm = yaml.safe_load(fm_raw)
        assert isinstance(fm, dict)
        assert fm.get("name") == sf.parent.name
        assert isinstance(fm.get("description"), str)
        assert len(fm["description"]) > 20
