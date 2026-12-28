## Summary

-

## Verification

- [ ] `uv run pre-commit run --all-files`
- [ ] `uv run pytest`
- [ ] `uv run python scripts/ci_eval_gate.py --check`
- [ ] Offline mock smoke (`run_ingest.py --provider mock`, `run_query.py --provider mock`) if pipeline touched

## Eval Impact

- Retrieval / chunking / indexing / graph impact: *(none / describe delta)*

<!-- agy-session: REPLACE_WITH_ANTIGRAVITY_CONVERSATION_ID -->
