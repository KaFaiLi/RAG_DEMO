---
name: rag-worktree-pr
description: >-
  End-to-end feature, bug-fix, and issue-to-PR workflow for RAG_DEMO using isolated
  git worktrees, offline verification gates, session-tagged PRs, and loop-safe
  review/CI feedback replies. Activate when starting a multi-file change, opening
  a PR, or addressing PR review / CI failure feedback in RAG_DEMO.
---

# RAG_DEMO Worktree & PR Authoring Runbook

Follow this procedure for every feature, bug fix, refactor, or `agent-ready` issue in `RAG_DEMO`.

## 1. Create & Bootstrap an Isolated Worktree

Never edit `main` directly for multi-file changes. Use the standardized worktree CLI (hardlinks packages from `uv`'s cache to avoid duplicating ~650 MB per worktree):

```powershell
uv run python scripts/dev_worktree.py create <slug> --branch feat/<slug>
```

- Branch prefixes: `feat/<slug>`, `fix/<slug>`, `refactor/<slug>`, `chore/<slug>`.
- Reuse the main corpus without re-downloading ~153 MB: pass `--raw-dir P:/Alan/Github/RAG_DEMO/data/raw` to `scripts/run_ingest.py`.
- Pass `--copy-env` only when running live Azure OpenAI checks (never stage `.env`).
- Always close `EnterpriseRAGPipeline` / SQLite / Qdrant handles in `try ... finally: pipeline.close()` so Windows file locks release cleanly.

## 2. Local Verification Gate (Run Before Pushing)

Run all checks inside the worktree before committing or pushing:

```powershell
uv run pre-commit run --all-files
uv run pytest
uv run python scripts/ci_eval_gate.py --check
```

If you modified ingestion, chunking, indexing, graph, or retrieval code, also run an offline mock smoke check:

```powershell
uv run python scripts/run_ingest.py --provider mock --reset --skip-vision --limit 15 --raw-dir P:/Alan/Github/RAG_DEMO/data/raw
uv run python scripts/run_query.py "Microsoft FY26 Q4 revenue" --provider mock --company Microsoft --top-k 3
```

> **Greenfield rule**: Do NOT add backward-compatibility shims, deprecated parameters, or legacy config aliases. Update all call sites, `config/config.yaml`, `AGENTS.md`, and `tests/` cleanly.

## 3. Open a Session-Tagged PR

Always write the PR body to a temporary file and pass `--body-file` (avoids Windows PowerShell escaping issues). Append your Antigravity session ID so the webhook sidecar routes CI failures and review comments directly back to this conversation:

```markdown
<!-- agy-session: <value of $env:ANTIGRAVITY_CONVERSATION_ID> -->
```

If implementing an issue, include `Closes #<issue_number>` in the PR body.

## 4. Respond to Review Feedback or CI Failure Alerts

1. Pull/rebase on `origin/main` if needed, fix every requested item in the worktree, and re-run `uv run pre-commit run --all-files`, `uv run pytest`, and `uv run python scripts/ci_eval_gate.py --check`.
2. Commit and `git push` (pushing automatically triggers GitHub Actions CI and notifies the PR's dedicated Reviewer session).
3. Post a short reply summary via `gh pr comment <num> --body-file ...` containing a standalone loop-prevention marker:
   ```markdown
   <!-- agy-author-reply -->
   ```

## 5. Post-Merge Cleanup

When the PR is merged into `main`, the `rag-demo-pr-trigger` sidecar automatically removes clean worktrees under `.worktrees/`, deletes the local branch, and fast-forwards `main`. If a Windows lock or dirty file blocks auto-removal, close any open handles and run:

```powershell
uv run python scripts/dev_worktree.py prune
```
