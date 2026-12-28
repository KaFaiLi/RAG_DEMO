"""Config-driven canonical company alias & keyword registry shared across RAG stages."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

logger = logging.getLogger(__name__)

_DEFAULT_ALIASES_PATH = (
    Path(__file__).resolve().parent.parent.parent / "config" / "company_aliases.yaml"
)


def normalize_filter_value(value: str | None) -> str | None:
    """Lowercase and collapse whitespace for case-insensitive payload pre-filtering."""
    if value is None:
        return None
    cleaned = " ".join(value.strip().lower().split())
    return cleaned or None


@dataclass(frozen=True)
class CompanyEntityRule:
    """Single canonical company rule with normalized aliases and extraction keywords."""

    canonical: str
    aliases: tuple[str, ...]
    match_keywords: tuple[str, ...]


class CompanyEntityRegistry:
    """Lookup table unifying company extraction, Qdrant pre-filter aliases & ParentStore queries."""

    def __init__(self, rules: list[CompanyEntityRule]) -> None:
        self.rules = list(rules)
        self._alias_to_group: dict[str, list[str]] = {}
        self._alias_to_canonical: dict[str, str] = {}
        for rule in self.rules:
            canonical_norm = normalize_filter_value(rule.canonical)
            raw_aliases = [canonical_norm] if canonical_norm else []
            for alias in rule.aliases:
                norm_alias = normalize_filter_value(alias)
                if norm_alias:
                    raw_aliases.append(norm_alias)
            group = list(dict.fromkeys(raw_aliases))
            for item in group:
                self._alias_to_group[item] = group
                self._alias_to_canonical[item] = rule.canonical

    @classmethod
    def from_yaml(cls, path: str | Path) -> CompanyEntityRegistry:
        """Load canonical company alias rules from a YAML file."""
        cfg_path = Path(path)
        raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
        entries: list[dict[str, Any]] = raw.get("companies", []) if isinstance(raw, dict) else []
        rules: list[CompanyEntityRule] = []
        for entry in entries:
            if not isinstance(entry, dict) or not entry.get("canonical"):
                continue
            canonical = str(entry["canonical"]).strip()
            aliases = tuple(
                str(a).strip().lower() for a in entry.get("aliases", []) if str(a).strip()
            )
            keywords = tuple(
                str(k).strip().lower()
                for k in entry.get("match_keywords", aliases)
                if str(k).strip()
            )
            rules.append(
                CompanyEntityRule(
                    canonical=canonical,
                    aliases=aliases or (canonical.lower(),),
                    match_keywords=keywords or (canonical.lower(),),
                )
            )
        return cls(rules)

    def aliases_for(self, company: str | None) -> list[str]:
        """Return normalized canonical + ticker/short aliases for ``company``."""
        norm = normalize_filter_value(company)
        if norm is None:
            return []
        return list(self._alias_to_group.get(norm, [norm]))

    def canonical_for(self, company: str | None) -> str | None:
        """Return canonical display name if ``company`` matches any known alias."""
        norm = normalize_filter_value(company)
        if norm is None:
            return None
        return self._alias_to_canonical.get(norm)

    def match_company(self, haystack_lower: str) -> str | None:
        """Match the first configured company rule against a lowercased text/filename haystack."""
        for rule in self.rules:
            if any(kw in haystack_lower for kw in rule.match_keywords):
                return rule.canonical
        return None


_REGISTRY_CACHE: dict[Path, CompanyEntityRegistry] = {}
_ACTIVE_REGISTRY: CompanyEntityRegistry | None = None


def load_entity_registry(path: str | Path | None = None) -> CompanyEntityRegistry:
    """Load (and cache) a ``CompanyEntityRegistry`` from ``path`` or the default YAML file."""
    target = Path(path) if path is not None else _DEFAULT_ALIASES_PATH
    resolved = target.resolve()
    cached = _REGISTRY_CACHE.get(resolved)
    if cached is not None:
        return cached
    if not resolved.exists():
        if path is not None:
            raise FileNotFoundError(f"Company aliases registry file not found: '{resolved}'")
        logger.warning(
            "Default company aliases file missing at '%s'; using empty registry", resolved
        )
        return CompanyEntityRegistry([])
    registry = CompanyEntityRegistry.from_yaml(resolved)
    _REGISTRY_CACHE[resolved] = registry
    return registry


def get_default_registry() -> CompanyEntityRegistry:
    """Return the active process-wide entity registry (loading default YAML lazily)."""
    global _ACTIVE_REGISTRY
    if _ACTIVE_REGISTRY is None:
        _ACTIVE_REGISTRY = load_entity_registry()
    return _ACTIVE_REGISTRY


def set_default_registry(registry: CompanyEntityRegistry) -> None:
    """Override the active process-wide entity registry (e.g. from ``AppConfig`` or tests)."""
    global _ACTIVE_REGISTRY
    _ACTIVE_REGISTRY = registry


def company_aliases_for(
    company: str | None,
    registry: CompanyEntityRegistry | None = None,
) -> list[str]:
    """Return normalized canonical + ticker/short aliases for ``company``."""
    return (registry or get_default_registry()).aliases_for(company)


def match_company(
    haystack_lower: str,
    registry: CompanyEntityRegistry | None = None,
) -> str | None:
    """Match a canonical company name against ``haystack_lower`` using the shared registry."""
    return (registry or get_default_registry()).match_company(haystack_lower)
