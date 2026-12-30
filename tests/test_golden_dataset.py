"""Offline integrity & stratification validation tests for golden evaluation datasets."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from src.evaluation.agent_metrics import load_verifier_cases
from src.evaluation.metrics import load_golden_dataset
from src.preprocessing.router import make_doc_id
from src.schemas import ExpectedNumber

_REPO_ROOT = Path(__file__).resolve().parent.parent
_MANIFEST_PATH = _REPO_ROOT / "data" / "raw" / "manifest.json"
_GOLDEN_PATH = _REPO_ROOT / "data" / "eval" / "golden.jsonl"
_CI_CORPUS_DIR = _REPO_ROOT / "data" / "eval" / "ci_corpus"
_CI_GOLDEN_PATH = _REPO_ROOT / "data" / "eval" / "ci_golden.jsonl"
_CI_VERIFIER_PATH = _REPO_ROOT / "data" / "eval" / "ci_verifier_cases.jsonl"


def _manifest_doc_ids() -> set[str]:
    payload = json.loads(_MANIFEST_PATH.read_text(encoding="utf-8"))
    files = payload.get("files", [])
    doc_ids: set[str] = set()
    for entry in files:
        rel = entry.get("relative_path") or entry.get("filename")
        if not rel:
            continue
        doc_ids.add(make_doc_id(Path(rel)))
    return doc_ids


def test_main_golden_dataset_schema_manifest_coverage_and_stratification() -> None:
    queries = load_golden_dataset(_GOLDEN_PATH)
    assert len(queries) >= 90

    seen_ids: set[str] = set()
    valid_doc_ids = _manifest_doc_ids()
    slice_counts: Counter[str] = Counter()

    for q in queries:
        assert q.query_id not in seen_ids, f"Duplicate query_id: {q.query_id}"
        seen_ids.add(q.query_id)
        assert q.query.strip()
        assert q.expected_route in {"fast_rag", "agentic", "global_map_reduce"}

        for tag in q.tags:
            slice_counts[tag] += 1

        if q.unanswerable:
            assert q.expected_doc_ids == [], f"Unanswerable {q.query_id} must have empty doc_ids"
            assert q.relevance_grades == {}
        else:
            assert q.expected_doc_ids, f"Answerable {q.query_id} missing expected_doc_ids"
            for did in q.expected_doc_ids:
                assert did in valid_doc_ids, (
                    f"{q.query_id} references unknown manifest doc_id '{did}'"
                )
            for did, grade in q.relevance_grades.items():
                assert did in valid_doc_ids, (
                    f"{q.query_id} relevance_grades references unknown doc_id '{did}'"
                )
                assert 1 <= grade <= 3
            for ep in q.expected_passages:
                assert ep.doc_id in q.expected_doc_ids, (
                    f"{q.query_id} expected_passage doc_id '{ep.doc_id}' not in expected_doc_ids"
                )
        for num in q.expected_numbers:
            if isinstance(num, ExpectedNumber):
                assert num.rel_tol >= 0.0
                assert num.abs_tol >= 0.0

    # Verify stratified coverage across all 7 required slices
    required_slices = {
        "paraphrase_semantic": 12,
        "table_numeric": 15,
        "temporal_disambiguation": 10,
        "multi_hop_cross_doc": 12,
        "multimodal_visual": 12,
        "bilingual_cjk_cross_lingual": 10,
        "unanswerable_near_miss": 10,
    }
    for slice_name, min_count in required_slices.items():
        assert slice_counts[slice_name] >= min_count, (
            f"Slice '{slice_name}' has {slice_counts[slice_name]} queries; expected >= {min_count}"
        )


def test_ci_golden_and_verifier_datasets_integrity() -> None:
    ci_queries = load_golden_dataset(_CI_GOLDEN_PATH)
    assert len(ci_queries) >= 34

    ci_doc_ids = {
        make_doc_id(p)
        for p in _CI_CORPUS_DIR.rglob("*")
        if p.is_file() and not p.name.startswith(".")
    }
    seen_ids: set[str] = set()
    unanswerable_count = 0
    multimodal_count = 0

    for q in ci_queries:
        assert q.query_id not in seen_ids
        seen_ids.add(q.query_id)
        assert q.expected_route in {"fast_rag", "agentic", "global_map_reduce"}
        if q.unanswerable:
            unanswerable_count += 1
            assert q.expected_doc_ids == []
        else:
            for did in q.expected_doc_ids:
                assert did in ci_doc_ids, f"{q.query_id} references missing ci_corpus doc '{did}'"
            for ep in q.expected_passages:
                assert ep.doc_id in q.expected_doc_ids
        if "multimodal" in q.tags:
            multimodal_count += 1

    assert unanswerable_count >= 4
    assert multimodal_count >= 6

    verifier_cases = load_verifier_cases(_CI_VERIFIER_PATH)
    assert len(verifier_cases) >= 20
    assert any(c.expected_passed for c in verifier_cases)
    assert any(not c.expected_passed for c in verifier_cases)
