"""Config-driven financial & regulatory synonym registry for query-side BM25 expansion."""

from __future__ import annotations

import logging
import re
from pathlib import Path

import yaml

logger = logging.getLogger(__name__)

_DEFAULT_SYNONYMS_PATH = (
    Path(__file__).resolve().parent.parent.parent / "config" / "financial_synonyms.yaml"
)


class FinancialSynonymRegistry:
    """Bidirectional query-side synonym/acronym lookup loaded from YAML."""

    def __init__(self, groups: list[tuple[str, ...]]) -> None:
        self.groups = [
            tuple(dict.fromkeys(t.strip().lower() for t in g if t.strip())) for g in groups
        ]
        self.groups = [g for g in self.groups if len(g) >= 2]
        self._compiled: list[tuple[tuple[tuple[str, re.Pattern[str]], ...], tuple[str, ...]]] = []
        for grp in self.groups:
            patterns: list[tuple[str, re.Pattern[str]]] = []
            for phrase in grp:
                if phrase.isascii():
                    pat = re.compile(
                        rf"(?<![a-z0-9]){re.escape(phrase)}(?![a-z0-9])", re.IGNORECASE
                    )
                else:
                    pat = re.compile(re.escape(phrase))
                patterns.append((phrase, pat))
            self._compiled.append((tuple(patterns), grp))

    @classmethod
    def from_yaml(cls, path: str | Path) -> FinancialSynonymRegistry:
        cfg_path = Path(path)
        raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
        entries = raw.get("synonyms", []) if isinstance(raw, dict) else []
        groups: list[tuple[str, ...]] = []
        for entry in entries:
            if isinstance(entry, list):
                cleaned = tuple(str(x).strip().lower() for x in entry if str(x).strip())
                if len(cleaned) >= 2:
                    groups.append(cleaned)
        return cls(groups)

    def expand_phrases(self, query: str, *, max_expansions: int = 12) -> list[str]:
        """Return peer synonym phrases matched in ``query`` (excluding already-present terms)."""
        if not query or not self._compiled:
            return []
        q_lower = query.lower()
        expansions: list[str] = []
        seen: set[str] = set()
        for patterns, grp in self._compiled:
            matched_phrases = {phrase for phrase, pat in patterns if pat.search(q_lower)}
            if not matched_phrases:
                continue
            for peer in grp:
                if peer not in matched_phrases and peer not in seen:
                    seen.add(peer)
                    expansions.append(peer)
                    if len(expansions) >= max_expansions:
                        return expansions
        return expansions


_SYNONYM_CACHE: dict[Path, FinancialSynonymRegistry] = {}
_DEFAULT_REGISTRY: FinancialSynonymRegistry | None = None


def load_synonym_registry(path: str | Path | None = None) -> FinancialSynonymRegistry:
    """Load (and cache) a ``FinancialSynonymRegistry`` from ``path`` or default YAML."""
    target = Path(path) if path is not None else _DEFAULT_SYNONYMS_PATH
    resolved = target.resolve()
    cached = _SYNONYM_CACHE.get(resolved)
    if cached is not None:
        return cached
    if not resolved.exists():
        if path is not None:
            raise FileNotFoundError(f"Financial synonyms file not found: '{resolved}'")
        logger.warning(
            "Default financial synonyms file missing at '%s'; using empty registry", resolved
        )
        return FinancialSynonymRegistry([])
    reg = FinancialSynonymRegistry.from_yaml(resolved)
    _SYNONYM_CACHE[resolved] = reg
    return reg


def get_default_synonym_registry() -> FinancialSynonymRegistry:
    global _DEFAULT_REGISTRY
    if _DEFAULT_REGISTRY is None:
        _DEFAULT_REGISTRY = load_synonym_registry()
    return _DEFAULT_REGISTRY
