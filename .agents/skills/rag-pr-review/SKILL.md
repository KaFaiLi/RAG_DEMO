---
name: rag-pr-review
description: >-
  Structured code review and merge runbook for RAG_DEMO pull requests. Activate
  when reviewing a PR, verifying merge compatibility in an isolated temporary
  worktree, auditing RAG invariants, or squash-merging after LGTM.
---

# RAG_DEMO PR Review & Merge Runbook

Follow this checklist when assigned to review a Pull Request on `KaFaiLi/RAG_DEMO`.

## 1. Inspect PR Context & CI Status

```powershell
gh pr view <num>
gh pr checks <num>
gh pr diff <num>
```

Check whether CI (`quality`, `tests`, `eval-gate`) passed and inspect any sticky `<!-- rag-eval-gate -->` metric-delta comment on the PR.

## 2. Verify in an Isolated Temporary Worktree

Never disturb existing author worktrees or modify `main`. Fetch the PR branch into a temporary review worktree:

```powershell
git fetch origin
git merge-tree $(git merge-base origin/main origin/<head_ref>) origin/main origin/<head_ref> | Select-Object -First 20
git worktree add .worktrees/_review-pr-<num> --detach origin/<head_ref>
Push-Location .worktrees/_review-pr-<num>
$env:UV_LINK_MODE = "hardlink"
uv sync --locked
uv run pre-commit run --all-files
uv run pytest
uv run python scripts/ci_eval_gate.py --check
Pop-Location
```

Always clean up the temporary review worktree in a `finally` block:

```powershell
git worktree remove --force .worktrees/_review-pr-<num>
```

## 3. Domain & Architecture Invariant Audit

Check every modified subsystem against `AGENTS.md`:
- **LangChain v1**: `create_agent` + `@tool` + `with_structured_output` + `src/llm_factory.py` (no deprecated `AgentExecutor` / `Chain`).
- **Azure Fail-Loud**: Missing/placeholder `.env` raises `AzureConfigError`; never silently fall back to mock vectors.
- **Windows Handle Safety**: Every `EnterpriseRAGPipeline` / `QdrantHybridStore` / SQLite store closes cleanly in `finally:`.
- **SQLite Atomicity & FK Integrity**: Multi-statement writes wrap in `_write_tx()` (`BEGIN IMMEDIATE` -> `COMMIT`/`ROLLBACK`); `ON CONFLICT DO UPDATE` (never `INSERT OR REPLACE` on parent tables); chunk large `IN (...)` parameter lists (`<= 200`).
- **Pre-Filtering Before ANN**: `RetrievalFilter` (including `tenant_id`, `acl_groups`, `sensitivities`) compiles into Qdrant / Graph pre-filters — never post-filtered in Python.
- **Greenfield Policy**: Do **not** request backward-compatibility shims or legacy config aliases.
- **`AGENTS.md` Budget**: Strictly `< 24,000` bytes.

## 4. Decision: Request Changes or LGTM + Squash-Merge

- **If changes are needed**: Post a concrete, file-and-line actionable review via `gh pr review <num> --comment --body-file ...`. Do NOT include `<!-- agy-lgtm -->`.
- **If clean and all CI checks pass**:
  1. Post closing approval comment containing a standalone `<!-- agy-lgtm -->` line (`gh pr review <num> --comment --body-file ...`).
  2. Squash-merge via `gh pr merge <num> --squash`.
  3. The webhook sidecar will automatically reap the author's merged worktree and archive this review thread.
