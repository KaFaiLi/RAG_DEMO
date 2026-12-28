"""Deterministic entity normalization, alias canonicalization & finance/regulatory gazetteer."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass

from src.indexing.entity_registry import CompanyEntityRegistry, get_default_registry
from src.indexing.vector_store import normalize_fiscal_period_key
from src.schemas import EntityType, GraphEntity

_SLUG_NON_ALNUM_RE = re.compile(r"[^a-z0-9\u4e00-\u9fff]+")
_FISCAL_PERIOD_RE = re.compile(
    r"(?<![A-Za-z0-9])(FY[\s_]?(?:20)?\d{2}[\s_]?Q[1-4]|Q[1-4][\s_]?FY[\s_]?(?:20)?\d{2}|FY[\s_]?(?:20)?\d{2})(?![A-Za-z0-9])",
    re.IGNORECASE,
)
_HKMA_SPM_CODE_RE = re.compile(
    r"\b(CA-G-\d+|CG-\d+|CR-G-\d+|GS-\d+|IC-G-\d+|LM-\d+|OR-\d+|AML-\d+|TM-G-\d+)\b",
    re.IGNORECASE,
)

_REGULATOR_NAMES: frozenset[str] = frozenset(
    {
        "Federal Reserve",
        "FDIC",
        "HKMA",
        "Bank of England PRA",
        "European Banking Authority",
        "UK FCA",
        "U.S. Treasury FSOC",
        "UK Dept for Business & Trade",
        "UK Insolvency Service",
        "HM Treasury OFSI",
        "HM Treasury",
        "BIS Basel Committee",
        "U.S. SEC",
        "World Bank",
    }
)


@dataclass(frozen=True)
class _CatalogEntry:
    canonical_name: str
    entity_type: EntityType
    aliases: tuple[str, ...]
    description: str


# Domain gazetteer covering regulations, key financial metrics, risks, segments & executives.
_DOMAIN_CATALOG: tuple[_CatalogEntry, ...] = (
    # Regulations & Supervisory Frameworks
    _CatalogEntry(
        "Basel III",
        "REGULATION",
        ("basel iii", "basel 3", "basel-iii", "basel3", "巴塞尔协议"),
        "BIS Basel III international banking capital and liquidity regulatory framework.",
    ),
    _CatalogEntry(
        "DFAST",
        "REGULATION",
        ("dfast", "dodd-frank act stress test", "supervisory stress test"),
        "Federal Reserve Dodd-Frank Act Stress Test framework and methodology.",
    ),
    _CatalogEntry(
        "Form 10-K",
        "REGULATION",
        ("form 10-k", "10-k", "10k"),
        "U.S. SEC Form 10-K annual financial report.",
    ),
    _CatalogEntry(
        "HKMA SPM CA-G-5",
        "REGULATION",
        ("ca-g-5", "supervisory review process"),
        "HKMA Supervisory Policy Manual module CA-G-5 on Supervisory Review Process and Pillar 2.",
    ),
    _CatalogEntry(
        "HKMA SPM CA-G-4",
        "REGULATION",
        ("ca-g-4", "validating risk rating systems"),
        "HKMA Supervisory Policy Manual module CA-G-4 on validating IRB risk rating systems.",
    ),
    _CatalogEntry(
        "HKMA SPM CG-1",
        "REGULATION",
        ("cg-1",),
        "HKMA Supervisory Policy Manual module CG-1 on Corporate Governance.",
    ),
    _CatalogEntry(
        "HKMA SPM GS-1",
        "REGULATION",
        ("gs-1",),
        "HKMA Supervisory Policy Manual module GS-1 on Climate Risk Management.",
    ),
    _CatalogEntry(
        "HKMA SPM GS-2",
        "REGULATION",
        ("gs-2", "transition planning"),
        "HKMA Supervisory Policy Manual module GS-2 on Net-Zero Transition Planning.",
    ),
    _CatalogEntry(
        "HKMA SPM OR-2",
        "REGULATION",
        ("or-2",),
        "HKMA Supervisory Policy Manual module OR-2 on Operational Resilience.",
    ),
    _CatalogEntry(
        "HKMA SPM LM-2",
        "REGULATION",
        ("lm-2",),
        "HKMA Supervisory Policy Manual module LM-2 on Sound Systems and Controls for Liquidity Risk.",
    ),
    _CatalogEntry(
        "HKMA SPM AML-1",
        "REGULATION",
        ("aml-1", "aml/cft", "anti-money laundering"),
        "HKMA Supervisory Policy Manual module AML-1 on Anti-Money Laundering and CFT.",
    ),
    _CatalogEntry(
        "OFSI Financial Sanctions",
        "REGULATION",
        ("ofsi", "financial sanctions", "sanctions breach"),
        "UK HM Treasury Office of Financial Sanctions Implementation compliance rules.",
    ),
    _CatalogEntry(
        "IMF SDDS",
        "REGULATION",
        ("imf sdds", "sdds template", "international reserves and foreign currency liquidity"),
        "IMF Special Data Dissemination Standard template for FX reserves and liquidity.",
    ),
    _CatalogEntry(
        "Pillar 2",
        "REGULATION",
        ("pillar 2", "pillar ii"),
        "Basel Pillar 2 supervisory review process for capital adequacy.",
    ),
    _CatalogEntry(
        "IRB Approach",
        "REGULATION",
        ("irb approach", "internal ratings-based"),
        "Internal Ratings-Based approach for regulatory credit risk capital.",
    ),
    # Financial & Prudential Metrics
    _CatalogEntry(
        "CET1 Capital Ratio",
        "FINANCIAL_METRIC",
        ("cet1", "common equity tier 1"),
        "Common Equity Tier 1 regulatory capital ratio.",
    ),
    _CatalogEntry(
        "Tier 1 Capital",
        "FINANCIAL_METRIC",
        ("tier 1", "tier 1 capital", "tier-1"),
        "Core Tier 1 bank regulatory capital.",
    ),
    _CatalogEntry(
        "AT1 Capital",
        "FINANCIAL_METRIC",
        ("at1", "additional tier 1"),
        "Additional Tier 1 capital instruments.",
    ),
    _CatalogEntry(
        "Tier 2 Capital",
        "FINANCIAL_METRIC",
        ("tier 2", "tier 2 capital"),
        "Supplementary Tier 2 regulatory capital.",
    ),
    _CatalogEntry(
        "Liquidity Coverage Ratio",
        "FINANCIAL_METRIC",
        ("lcr", "liquidity coverage ratio"),
        "Basel III Liquidity Coverage Ratio measuring 30-day HQLA buffer.",
    ),
    _CatalogEntry(
        "Net Stable Funding Ratio",
        "FINANCIAL_METRIC",
        ("nsfr", "net stable funding ratio"),
        "Basel III Net Stable Funding Ratio measuring structural funding stability.",
    ),
    _CatalogEntry(
        "Assets Under Management",
        "FINANCIAL_METRIC",
        ("assets under management", "aum"),
        "Total client assets managed by an investment firm.",
    ),
    _CatalogEntry(
        "Pre-Provision Net Revenue",
        "FINANCIAL_METRIC",
        ("ppnr", "pre-provision net revenue"),
        "Bank net revenue before credit loss provisions used in stress tests.",
    ),
    _CatalogEntry(
        "Diluted EPS",
        "FINANCIAL_METRIC",
        ("diluted eps", "earnings per share"),
        "Diluted earnings per share.",
    ),
    _CatalogEntry(
        "Operating Income",
        "FINANCIAL_METRIC",
        ("operating income",),
        "Operating income from core business activities.",
    ),
    _CatalogEntry(
        "Loan-to-Value Ratio",
        "FINANCIAL_METRIC",
        ("loan-to-value", "loan to value", "ltv ratio"),
        "Mortgage loan-to-value ratio.",
    ),
    _CatalogEntry(
        "Gross Value Added",
        "FINANCIAL_METRIC",
        ("gross value added", "gva"),
        "Macroeconomic gross value added output metric.",
    ),
    # Risk Factors
    _CatalogEntry(
        "Liquidity Risk",
        "RISK_FACTOR",
        ("liquidity risk", "funding risk", "流动性风险"),
        "Risk of insufficient liquid assets or funding stress.",
    ),
    _CatalogEntry(
        "Credit Risk",
        "RISK_FACTOR",
        ("credit risk", "loan loss", "delinquency"),
        "Risk of borrower default or credit portfolio deterioration.",
    ),
    _CatalogEntry(
        "Operational Resilience",
        "RISK_FACTOR",
        ("operational resilience", "operational risk", "tolerance for disruption"),
        "Ability to maintain critical operations under severe disruption.",
    ),
    _CatalogEntry(
        "Climate Transition Risk",
        "RISK_FACTOR",
        ("climate risk", "climate transition", "net-zero", "transition risk"),
        "Financial risks arising from climate change and net-zero transition.",
    ),
    _CatalogEntry(
        "GenAI Governance Risk",
        "RISK_FACTOR",
        ("generative artificial intelligence", "genai", "ai governance"),
        "Consumer protection, model, and governance risks from generative AI.",
    ),
    _CatalogEntry(
        "Financial Stability Risk",
        "RISK_FACTOR",
        ("financial stability", "asset valuations", "borrowing leverage"),
        "Systemic financial stability, valuation, and leverage vulnerabilities.",
    ),
    _CatalogEntry(
        "Fraud Risk",
        "RISK_FACTOR",
        ("fraud cases", "fraud risk"),
        "Financial fraud and compliance incident risks.",
    ),
    # Product Segments / Infrastructure
    _CatalogEntry(
        "Microsoft Cloud",
        "PRODUCT_SEGMENT",
        ("microsoft cloud",),
        "Microsoft commercial cloud revenue segment.",
    ),
    _CatalogEntry(
        "Faster Payment System",
        "PRODUCT_SEGMENT",
        ("faster payment system", "fps payment"),
        "Hong Kong HKMA Faster Payment System real-time payment rail.",
    ),
    _CatalogEntry(
        "Exchange Fund",
        "PRODUCT_SEGMENT",
        ("exchange fund",),
        "Hong Kong Exchange Fund managed by HKMA.",
    ),
    _CatalogEntry(
        "Currency Board Account",
        "PRODUCT_SEGMENT",
        ("currency board account", "certificates of indebtedness", "aggregate balance"),
        "HKMA Currency Board Account backing Hong Kong's Linked Exchange Rate System.",
    ),
    _CatalogEntry(
        "Residential Mortgage Survey",
        "PRODUCT_SEGMENT",
        ("residential mortgage survey",),
        "HKMA monthly survey of residential mortgage lending in Hong Kong.",
    ),
    # Key Executives
    _CatalogEntry(
        "Satya Nadella",
        "PERSON",
        ("satya nadella",),
        "Chairman and CEO of Microsoft.",
    ),
    _CatalogEntry(
        "Amy Hood",
        "PERSON",
        ("amy hood",),
        "Executive Vice President and CFO of Microsoft.",
    ),
)

_VALID_ENTITY_TYPES: frozenset[str] = frozenset(
    {
        "ORGANIZATION",
        "REGULATOR",
        "PERSON",
        "REGULATION",
        "FINANCIAL_METRIC",
        "RISK_FACTOR",
        "PRODUCT_SEGMENT",
        "LOCATION",
        "FISCAL_PERIOD",
        "EVENT",
        "DOCUMENT",
    }
)


def normalize_alias(text: str) -> str:
    """Normalize entity name/alias for deterministic case-insensitive matching."""
    return " ".join(text.strip().lower().split())


def slugify_entity_name(name: str) -> str:
    """Create a deterministic, ASCII/CJK-safe slug for canonical entity IDs."""
    cleaned = _SLUG_NON_ALNUM_RE.sub("_", name.strip().lower()).strip("_")
    if cleaned:
        return cleaned[:80]
    return hashlib.sha256(name.encode("utf-8")).hexdigest()[:12]


def make_entity_id(entity_type: EntityType, canonical_name: str) -> str:
    """Build deterministic canonical entity ID ``{type}:{slug}``."""
    return f"{entity_type.lower()}:{slugify_entity_name(canonical_name)}"


def make_relation_id(source_id: str, relation_type: str, target_id: str) -> str:
    """Build deterministic relation ID from normalized directed triple."""
    norm_rel = re.sub(r"[^A-Z0-9_]+", "_", relation_type.strip().upper()).strip("_") or "RELATED_TO"
    digest = hashlib.sha256(f"{source_id}|{norm_rel}|{target_id}".encode()).hexdigest()[:16]
    return f"rel:{digest}"


def normalize_relation_type(relation_type: str) -> str:
    """Normalize relation labels to UPPER_SNAKE_CASE."""
    cleaned = re.sub(r"[^A-Za-z0-9]+", "_", relation_type.strip()).strip("_").upper()
    return cleaned or "RELATED_TO"


class EntityCanonicalizer:
    """Resolves surface mentions and LLM entities to canonical ``GraphEntity`` definitions."""

    def __init__(self, entity_registry: CompanyEntityRegistry | None = None) -> None:
        self._alias_index: dict[str, _CatalogEntry] = {}
        self._entries: list[_CatalogEntry] = []
        registry = entity_registry or get_default_registry()

        # 1. Seed organizations & regulators from shared CompanyEntityRegistry rules
        for rule in registry.rules:
            canonical = rule.canonical
            etype: EntityType = "REGULATOR" if canonical in _REGULATOR_NAMES else "ORGANIZATION"
            all_aliases = tuple(
                dict.fromkeys(
                    [
                        normalize_alias(canonical),
                        *(normalize_alias(a) for a in rule.aliases if len(a.strip()) >= 2),
                    ]
                )
            )
            entry = _CatalogEntry(
                canonical_name=canonical,
                entity_type=etype,
                aliases=all_aliases,
                description=f"{canonical} ({etype.lower().replace('_', ' ')}).",
            )
            self._register_entry(entry)

        # 2. Seed finance/regulatory domain catalog
        for entry in _DOMAIN_CATALOG:
            self._register_entry(entry)

        # 3. Compile boundary-safe regex patterns (skip overly short/noisy aliases)
        patterns: list[tuple[re.Pattern[str], _CatalogEntry]] = []
        seen_terms: set[str] = set()
        alias_pairs: list[tuple[str, _CatalogEntry]] = []
        for entry in self._entries:
            for alias in entry.aliases:
                if len(alias) < 3 or alias == "fed":
                    continue
                alias_pairs.append((alias, entry))

        # Longest match first so "HKMA SPM CA-G-5" matches before shorter tokens
        alias_pairs.sort(key=lambda pair: len(pair[0]), reverse=True)
        for alias, entry in alias_pairs:
            if alias in seen_terms:
                continue
            seen_terms.add(alias)
            escaped = re.escape(alias)
            if alias.isascii():
                pat = re.compile(rf"(?<![A-Za-z0-9]){escaped}(?![A-Za-z0-9])", re.IGNORECASE)
            else:
                pat = re.compile(escaped)
            patterns.append((pat, entry))
        self._scan_patterns = patterns

    def _register_entry(self, entry: _CatalogEntry) -> None:
        self._entries.append(entry)
        self._alias_index[normalize_alias(entry.canonical_name)] = entry
        for alias in entry.aliases:
            norm = normalize_alias(alias)
            if norm and norm not in self._alias_index:
                self._alias_index[norm] = entry

    def canonicalize(
        self,
        name: str,
        entity_type: str | None = None,
        description: str = "",
        aliases: list[str] | None = None,
    ) -> GraphEntity:
        """Normalize a raw entity name/type into a canonical ``GraphEntity``."""
        raw_clean = " ".join(name.strip().split())
        norm = normalize_alias(raw_clean)

        # Fiscal period canonicalization
        if entity_type and entity_type.upper() == "FISCAL_PERIOD":
            fp = normalize_fiscal_period_key(raw_clean) or norm
            canon_fp = fp.upper()
            return GraphEntity(
                entity_id=make_entity_id("FISCAL_PERIOD", canon_fp),
                name=canon_fp,
                entity_type="FISCAL_PERIOD",
                description=description or f"Fiscal reporting period {canon_fp}.",
                aliases=sorted(
                    {
                        norm,
                        normalize_alias(canon_fp),
                        *(normalize_alias(a) for a in (aliases or []) if a.strip()),
                    }
                ),
            )

        # Catalog hit (merges aliases across deterministic + LLM extractors)
        if entry := self._alias_index.get(norm):
            merged_aliases = sorted(
                {
                    *entry.aliases,
                    norm,
                    *(normalize_alias(a) for a in (aliases or []) if a.strip()),
                }
            )
            return GraphEntity(
                entity_id=make_entity_id(entry.entity_type, entry.canonical_name),
                name=entry.canonical_name,
                entity_type=entry.entity_type,
                description=description
                if len(description) > len(entry.description)
                else entry.description,
                aliases=merged_aliases,
            )

        # HKMA SPM module codes (e.g., CA-G-5 -> HKMA SPM CA-G-5)
        if m := _HKMA_SPM_CODE_RE.fullmatch(raw_clean):
            code = m.group(1).upper()
            canon_name = f"HKMA SPM {code}"
            return GraphEntity(
                entity_id=make_entity_id("REGULATION", canon_name),
                name=canon_name,
                entity_type="REGULATION",
                description=description or f"HKMA Supervisory Policy Manual module {code}.",
                aliases=sorted({normalize_alias(code), normalize_alias(canon_name)}),
            )

        # Fallback generic entity
        resolved_type_str = (entity_type or "ORGANIZATION").strip().upper()
        resolved_type: EntityType = (
            resolved_type_str if resolved_type_str in _VALID_ENTITY_TYPES else "ORGANIZATION"  # type: ignore[assignment]
        )
        merged_aliases = sorted(
            {
                norm,
                *(normalize_alias(a) for a in (aliases or []) if a.strip()),
            }
        )
        return GraphEntity(
            entity_id=make_entity_id(resolved_type, raw_clean),
            name=raw_clean,
            entity_type=resolved_type,
            description=description,
            aliases=merged_aliases,
        )

    def extract_catalog_mentions(self, text: str) -> list[tuple[GraphEntity, str]]:
        """Scan free text for canonical catalog entities, HKMA SPM codes & fiscal periods."""
        if not text:
            return []
        found: dict[str, tuple[GraphEntity, str]] = {}

        for pat, entry in self._scan_patterns:
            m = pat.search(text)
            if m is not None:
                ent = GraphEntity(
                    entity_id=make_entity_id(entry.entity_type, entry.canonical_name),
                    name=entry.canonical_name,
                    entity_type=entry.entity_type,
                    description=entry.description,
                    aliases=list(entry.aliases),
                )
                found.setdefault(ent.entity_id, (ent, m.group(0)))

        for m in _HKMA_SPM_CODE_RE.finditer(text):
            ent = self.canonicalize(m.group(1), entity_type="REGULATION")
            found.setdefault(ent.entity_id, (ent, m.group(0)))

        for m in _FISCAL_PERIOD_RE.finditer(text):
            ent = self.canonicalize(m.group(1), entity_type="FISCAL_PERIOD")
            found.setdefault(ent.entity_id, (ent, m.group(0)))

        return list(found.values())
