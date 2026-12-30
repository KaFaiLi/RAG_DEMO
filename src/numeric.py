"""Shared scale-, currency-, sign-, and unit-aware financial numeric parsing and matching."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

from src.schemas import NumberScale, NumberUnit

SCALE_MULTIPLIERS: dict[NumberScale, float] = {
    "raw": 1.0,
    "thousand": 1e3,
    "ten_thousand": 1e4,
    "million": 1e6,
    "hundred_million": 1e8,
    "billion": 1e9,
    "trillion": 1e12,
}

_DOLLAR_CURRENCIES: frozenset[str] = frozenset({"USD", "HKD", "SGD", "CAD", "AUD", "TWD"})
_YEN_YUAN_CURRENCIES: frozenset[str] = frozenset({"JPY", "CNY"})

_CURRENCY_PREFIX_PATTERN = (
    r"(?:(?:US|HK|S|C|A|NT|USD|HKD|SGD|CAD|AUD|TWD)\$|"
    r"(?:USD|HKD|SGD|CAD|AUD|TWD|EUR|GBP|CNY|RMB|JPY)[ \t]+|"
    r"(?:美元|美金|港元|港幣|港币|人民幣|人民币|歐元|欧元|英鎊|英镑|日元|日圓|日圆)[ \t]*|"
    r"\$|£|€|¥|￥)"
)
_NUMBER_BODY_PATTERN = r"(?:\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)"
_UNIT_ATTACHED_SUFFIX_PATTERN = r"(?:%|bps|bp|x)(?![A-Za-z0-9_])"
_UNIT_SPACED_SUFFIX_PATTERN = (
    r"[ \t]+(?:percentage[ \t]+points?|basis[ \t]+points?|percent|pct|pp|bps|bp)(?![A-Za-z0-9_])"
)
_SCALE_ATTACHED_SUFFIX_PATTERN = (
    r"(?:bn|bln|bil|mn|mln|mil|tn|tril|MM|mm|"
    r"萬億|万亿|十億|十亿|百萬|百万|萬|万|億|亿|兆|[bBmMtTkK])(?![A-Za-z0-9_])"
)
_SCALE_SPACED_SUFFIX_PATTERN = (
    r"[ \t]+(?:trillions?|billions?|millions?|thousands?|bn|bln|bil|mn|mln|mil|tn|tril|MM|"
    r"萬億|万亿|十億|十亿|百萬|百万|萬|万|億|亿|兆|[BMTK])(?![A-Za-z0-9_])"
)
_TRAILING_CURRENCY_PATTERN = (
    r"(?:"
    r"[ \t]+(?:USD|HKD|SGD|CAD|AUD|TWD|EUR|GBP|CNY|RMB|JPY)(?![A-Za-z0-9_])"
    r"|[ \t]+(?i:U\.?S\.?[ \t]+dollars?|(?:HK|Hong[ \t]+Kong)[ \t]+dollars?|"
    r"Singapore[ \t]+dollars?|Canadian[ \t]+dollars?|Australian[ \t]+dollars?|"
    r"(?:New[ \t]+)?Taiwan[ \t]+dollars?|dollars?|euros?|pounds?(?:[ \t]+sterling)?|"
    r"(?:Japanese[ \t]+)?yen|yuan|renminbi)(?![A-Za-z0-9_])"
    r"|[ \t]*元?(?:港元|港幣|港币|美元|美金|人民幣|人民币|歐元|欧元|英鎊|英镑|日元|日圓|日圆|新台幣|新台币)"
    r")"
)

_PARSED_NUM_RE = re.compile(
    rf"(?P<acct>\([ \t]*(?P<acur>{_CURRENCY_PREFIX_PATTERN})[ \t]*(?P<anum>{_NUMBER_BODY_PATTERN})"
    rf"(?:(?P<ausuf>{_UNIT_ATTACHED_SUFFIX_PATTERN}|{_UNIT_SPACED_SUFFIX_PATTERN})"
    rf"|(?P<assuf>{_SCALE_ATTACHED_SUFFIX_PATTERN}|{_SCALE_SPACED_SUFFIX_PATTERN})?"
    rf"(?P<atcur>{_TRAILING_CURRENCY_PATTERN})?)[ \t]*\))"
    rf"|"
    rf"(?<![A-Za-z0-9_])"
    rf"(?:(?P<sign1>[-−])[ \t]*)?(?P<cur>{_CURRENCY_PREFIX_PATTERN})?(?P<sign2>[-−])?"
    rf"(?P<num>{_NUMBER_BODY_PATTERN})"
    rf"(?:(?P<usuf>{_UNIT_ATTACHED_SUFFIX_PATTERN}|{_UNIT_SPACED_SUFFIX_PATTERN})"
    rf"|(?P<ssuf>{_SCALE_ATTACHED_SUFFIX_PATTERN}|{_SCALE_SPACED_SUFFIX_PATTERN})?"
    rf"(?P<tcur>{_TRAILING_CURRENCY_PATTERN})?)"
    rf"(?![A-Za-z0-9_])"
)

_SPELLED_CURRENCY_WORD_RE = re.compile(
    r"\b(?:dollars?|euros?|pounds?|yen|yuan|renminbi)\b",
    re.IGNORECASE,
)

# Non-substantive context guards for bare numbers in prose
_LEADING_IDENTIFIER_RE = re.compile(
    r"(?:\b(?:note|footnote|item|section|part|slide|page|table|chart|figure|exhibit|"
    r"appendix|pillar|tier|module|rule|chapter|schedule|form|basel|no\.?)\s+)$",
    re.IGNORECASE,
)
_HYPHEN_CODE_BEFORE_RE = re.compile(r"[A-Za-z]-$")
_HYPHEN_CODE_AFTER_RE = re.compile(r"^-[A-Za-z]")
_MONTH_NAMES = (
    r"jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|"
    r"jul(?:y)?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?"
)
_MONTH_BEFORE_RE = re.compile(rf"\b(?:{_MONTH_NAMES})\.?\s+$", re.IGNORECASE)
_MONTH_AFTER_RE = re.compile(rf"^\s+(?:{_MONTH_NAMES})\b", re.IGNORECASE)

# Table unit-header & currency-header detection patterns
_PAREN_SEGMENT_RE = re.compile(r"[(\（]([^()\（\）\n]{2,80})[)\）]")
_PAREN_CURRENCY_SEGMENT_RE = re.compile(r"[(\（]([^()\（\）\n]{1,80})[)\）]")
_THOUSANDS_APOSTROPHE_RE = re.compile(r"(?:['’]|(?:\$|£|€|¥|￥)\s*)000s?\b", re.IGNORECASE)
_ANY_DIGIT_RE = re.compile(r"\d")
_NON_CURRENCY_OF_RE = re.compile(
    r"\b(?:thousands?|millions?|billions?|trillions?)\s+of\s+"
    r"(?!(?:u\.?s\.?\s+|hk\s+|hong\s+kong\s+|singapore\s+|canadian\s+|australian\s+|"
    r"(?:new\s+)?taiwan\s+)?dollars?\b|pounds?\b|euros?\b|(?:japanese\s+)?yen\b|"
    r"yuan\b|rmb\b|renminbi\b|shares?\b)[a-z]",
    re.IGNORECASE,
)
_ISO_CODES_CI = r"usd|hkd|sgd|cad|aud|twd|eur|gbp|cny|rmb|jpy"
_PAREN_CURRENCY_SHORT_RE = re.compile(
    rf"(?:(?:us|hk|s|c|a|nt)?\$|\b(?:{_ISO_CODES_CI})\b|[£€¥￥])\s*"
    r"(?P<tok>'000|’000|000s?|trillions?|billions?|millions?|thousands?|"
    r"tn|tril|bn|bln|bil|mn|mln|mil|mm|[kmbt])\b",
    re.IGNORECASE,
)
_PAREN_WORD_SCALE_RE = re.compile(
    r"(?:\b(?:in|units?|amounts?|figures?|values?|expressed\s+in)\b[^()\n]{0,24})?"
    r"\b(?P<tok>trillions?|billions?|millions?|thousands?)\b",
    re.IGNORECASE,
)
_PAREN_ONLY_SCALE_RE = re.compile(
    rf"^\s*(?:in\s+)?(?:(?:us|hk|s|c|a|nt)?\$|(?:{_ISO_CODES_CI})|[£€¥￥])?\s*"
    r"(?:in\s+)?(?P<tok>'000|’000|000s?|trillions?|billions?|millions?|thousands?|"
    r"tn|tril|bn|bln|bil|mn|mln|mil|mm|[kmbt])"
    r"(?:\s*(?:,|;|except\b|of\s+(?:u\.?s\.?\s+|hk\s+)?(?:dollars?|pounds?|euros?|yen|yuan|rmb|renminbi)).*)?$",
    re.IGNORECASE,
)
_EXPLICIT_UNIT_DECL_RE = re.compile(
    r"\b(?:units?|amounts?|figures?|values?|stated|expressed|reported)\s*"
    r"(?::|\bin\b|\bare\s+in\b)\s*"
    rf"(?:(?:us|hk|s|c|a|nt)?\$|(?:{_ISO_CODES_CI})\s*|[£€¥￥])?\s*"
    r"(?P<tok>'000|’000|000s?|trillions?|billions?|millions?|thousands?|"
    r"tn|tril|bn|bln|bil|mn|mln|mil|mm|[kmbt])\b",
    re.IGNORECASE,
)
_IN_SCALE_CURRENCY_RE = re.compile(
    r"\b(?:all\s+)?(?:dollar\s+|monetary\s+)?(?:amounts?\s+)?in\s+"
    r"(?:(?:us|hk|s|c|a|nt)?\$\s*)?"
    r"(?P<tok>trillions?|billions?|millions?|thousands?)\b"
    r"(?:\s+of\s+(?:u\.?s\.?\s+|hk\s+|hong\s+kong\s+)?(?:dollars?|pounds?|euros?|yen|yuan|rmb|renminbi))?"
    r"(?=\s*[,;.)\n|]|$)",
    re.IGNORECASE,
)
_CJK_UNIT_DECL_RE = re.compile(
    r"(?:單位|单位)\s*[：:]\s*[^\n)）|]{0,10}?(?P<cjk>萬億|万亿|十億|十亿|百萬|百万|千|萬|万|億|亿|兆)"
)
_CJK_PAREN_UNIT_RE = re.compile(
    r"[(\（][^()\（\）\n]{0,14}?(?P<cjk>萬億|万亿|十億|十亿|百萬|百万|千元|萬元|万元|億元|亿元|兆元)[^()\（\）\n]{0,10}[)\）]"
)

# Explicit table-currency detection patterns
_ISO_SYMBOL_HEADER_RE = re.compile(
    r"\b(?P<iso>USD|HKD|SGD|CAD|AUD|TWD|EUR|GBP|CNY|RMB|JPY)\s*"
    r"[(\（]\s*(?:(?:US|HK|S|C|A|NT)?\$|£|€|¥|￥)[^()\（\）\n]{0,30}[)\）]",
    re.IGNORECASE,
)
_EXPLICIT_CURRENCY_DECL_RE = re.compile(
    r"\b(?:currency|currencies|units?|amounts?|figures?|values?|stated|expressed|reported)\s*"
    r"(?::|\bin\b|\bare\s+in\b)\s*(?P<body>[^\n;,|]{0,48})",
    re.IGNORECASE,
)
_IN_SCALE_OF_CURRENCY_RE = re.compile(
    r"\b(?:all\s+)?(?:monetary\s+)?(?:amounts?\s+)?in\s+"
    r"(?P<body>(?:(?:us|hk|s|c|a|nt)?\$|(?:usd|hkd|sgd|cad|aud|twd|eur|gbp|cny|rmb|jpy)\b|[£€¥￥])"
    r"[^\n;,.)|]{0,32}"
    r"|(?:trillions?|billions?|millions?|thousands?)\s+of\s+"
    r"(?:u\.?s\.?\s+|hk\s+|hong\s+kong\s+|singapore\s+|canadian\s+|australian\s+|"
    r"(?:new\s+)?taiwan\s+)?(?:dollars?|pounds?(?:\s+sterling)?|euros?|(?:japanese\s+)?yen|yuan|rmb|renminbi))",
    re.IGNORECASE,
)
_CJK_CURRENCY_DECL_RE = re.compile(
    r"(?:單位|单位|幣種|币种|貨幣單位|货币单位)\s*[：:]\s*(?P<body>[^\n)）|,;]{1,20})"
)

# Currency token scanners inside header/parenthetical bodies
_PREFIX_DOLLAR_SYM_RE = re.compile(
    r"(?<![A-Za-z])(?P<sym>US\$|HK\$|S\$|C\$|A\$|NT\$|USD\$|HKD\$|SGD\$|CAD\$|AUD\$|TWD\$)",
    re.IGNORECASE,
)
_ISO_CODE_IN_HEADER_RE = re.compile(
    r"\b(?P<iso>USD|HKD|EUR|GBP|CNY|RMB|JPY)\b"
    r"|\b(?P<iso_upper>SGD|CAD|AUD|TWD)\b"
)
_SPELLED_CURRENCY_IN_HEADER_RE = re.compile(
    r"\b(?P<name>u\.?s\.?\s+dollars?|(?:hk|hong\s+kong)\s+dollars?|"
    r"singapore\s+dollars?|canadian\s+dollars?|australian\s+dollars?|"
    r"(?:new\s+)?taiwan\s+dollars?|euros?|pounds?(?:\s+sterling)?|"
    r"(?:japanese\s+)?yen|yuan|renminbi|dollars?)\b",
    re.IGNORECASE,
)
_CJK_CURRENCY_IN_HEADER_RE = re.compile(
    r"(?P<cjk>港元|港幣|港币|美元|美金|人民幣|人民币|歐元|欧元|英鎊|英镑|日元|日圓|日圆|"
    r"新台幣|新台币|台幣|台币|新加坡元|新元|加拿大元|加元|澳元|澳幣|澳币)"
)
_BARE_DOLLAR_SYM_RE = re.compile(r"(?<![A-Za-z])\$")

# Negative polarity detection patterns
_BIPOLAR_HEADER_RE = re.compile(
    r"\b(?:income|profit|earnings?|gains?|inflows?|increase|surplus)\s*"
    r"(?:\(\s*(?:loss(?:es)?|outflows?|decrease|deficit)\s*\)"
    r"|/\s*(?:loss(?:es)?|outflows?|decrease|deficit)\b)",
    re.IGNORECASE,
)
_CLAUSE_BOUNDARY_RE = re.compile(
    r"(?:[\n;|。！？!?]|(?<!\b[A-Za-z])\.(?=\s|$)|"
    r"\b(?:while|whereas|but|however|versus|vs\.?)\b)",
    re.IGNORECASE,
)
_RIGHT_BOUNDARY_RE = re.compile(
    r"(?:[,;\n|。！？!?]|(?<!\b[A-Za-z])\.(?=\s|$)|"
    r"\b(?:while|whereas|but|however|versus|vs\.?|and|or|to|from)\b)",
    re.IGNORECASE,
)
_NEG_ENTITY_CUE_RE = re.compile(
    r"(?:\b(?:net\s+loss(?:es)?|operating\s+loss(?:es)?|loss(?:es)?|deficits?|"
    r"net\s+outflows?|outflows?|impairments?|charges?|depletion|shortfalls?|"
    r"negative|write-?downs?)\b|"
    r"虧損|亏损|淨流出|净流出|流出|赤字|減值|减值)",
    re.IGNORECASE,
)
_NEG_DIRECTIONAL_CUE_RE = re.compile(
    r"(?:\b(?:declin(?:e|ed|ing)|decreas(?:e|ed|ing)|drop(?:ped|ping)?|fell|fall(?:ing)?|"
    r"contract(?:ion|ed|ing)|compress(?:ion|ed|ing)|down|reduc(?:ed|ing|tion)|"
    r"lower|narrow(?:ed|ing))\b|"
    r"下降|減少|减少|下跌|收窄|下滑)",
    re.IGNORECASE,
)
_RIGHT_POST_NEG_CUE_RE = re.compile(
    r"(?:\b(?:net\s+loss(?:es)?|operating\s+loss(?:es)?|loss(?:es)?|deficits?|"
    r"net\s+outflows?|outflows?|impairments?|charges?|depletion|shortfalls?|"
    r"negative|write-?downs?|decline|decrease|drop|fall|contraction|compression|"
    r"reduction|lower|down)\b|"
    r"虧損|亏损|淨流出|净流出|流出|赤字|減值|减值|下降|減少|减少|下跌|收窄|下滑)",
    re.IGNORECASE,
)
_POS_OVERRIDE_CUE_RE = re.compile(
    r"(?:\b(?:grew|growth|increas(?:e|ed|ing)|rose|ris(?:e|ing)|expand(?:ed|ing)|"
    r"expansion|gain(?:s|ed)?|inflows?|surplus|positive|up|higher|widened)\b|"
    r"(?<!\bin\s)\b(?:net\s+income|operating\s+income|profits?)\b|"
    r"增長|增长|上升|增加|盈利|淨流入|净流入)",
    re.IGNORECASE,
)
_NEGATED_PREFIX_RE = re.compile(
    r"(?:\b(?:no|not|without|zero|non-?)\s*$|無$|无$|未$|非$)", re.IGNORECASE
)
_LEVEL_PREP_RE = re.compile(r"\b(?:to|from)\b", re.IGNORECASE)
_SIMPLE_LIST_JOIN_RE = re.compile(r"^\s*(?:,|/|and|or|to|&|和|及|與|与|至)\s*$", re.IGNORECASE)
_FOLLOWING_NUMBER_RE = re.compile(r"^\s*(?:by\s+)?(?:[-−]?\s*(?:[A-Z]{0,3}\$|[£€¥￥])?\s*\d)")

# Calculator label scale/unit hints
_LABEL_BPS_RE = re.compile(r"\b(?:bps|bp|basis\s+points?)\b", re.IGNORECASE)
_LABEL_PCT_RE = re.compile(
    r"(?:%|\b(?:percent(?:age)?|pct|percentage\s+points?|pp)\b)",
    re.IGNORECASE,
)
_LABEL_SCALE_RE = re.compile(
    rf"(?:(?:us|hk|s|c|a|nt)?\$|\b(?:{_ISO_CODES_CI})\b|[£€¥￥])\s*"
    r"(?P<tok>trillions?|billions?|millions?|thousands?|tn|tril|bn|bln|bil|mn|mln|mil|mm|[kmbt])\b"
    r"|\b(?P<word>trillions?|billions?|millions?|thousands?)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class ParsedNumber:
    """Scale-, currency-, and unit-aware numeric token extracted from financial text."""

    raw_text: str
    raw_value: float
    scale: NumberScale
    multiplier: float
    normalized_value: float
    unit: NumberUnit
    has_explicit_scale: bool
    start: int = 0
    end: int = 0
    currency_code: str | None = None


def _parse_currency_token(token: str | None) -> str | None:
    if not token:
        return None
    s = token.strip()
    if not s:
        return None
    up = s.upper()
    s_cjk = s.lstrip("元")

    if up in {"US$", "USD", "USD$"} or re.fullmatch(r"U\.?S\.?\s+DOLLARS?", up):
        return "USD"
    if up in {"HK$", "HKD", "HKD$"} or re.fullmatch(r"(?:HK|HONG\s+KONG)\s+DOLLARS?", up):
        return "HKD"
    if up in {"S$", "SGD", "SGD$"} or re.fullmatch(r"SINGAPORE\s+DOLLARS?", up):
        return "SGD"
    if up in {"C$", "CAD", "CAD$"} or re.fullmatch(r"CANADIAN\s+DOLLARS?", up):
        return "CAD"
    if up in {"A$", "AUD", "AUD$"} or re.fullmatch(r"AUSTRALIAN\s+DOLLARS?", up):
        return "AUD"
    if up in {"NT$", "TWD", "TWD$"} or re.fullmatch(r"(?:NEW\s+)?TAIWAN\s+DOLLARS?", up):
        return "TWD"
    if up in {"€", "EUR"} or re.fullmatch(r"EUROS?", up):
        return "EUR"
    if up in {"£", "GBP"} or re.fullmatch(r"POUNDS?(?:\s+STERLING)?", up):
        return "GBP"
    if up in {"RMB", "CNY", "YUAN", "RENMINBI"}:
        return "CNY"
    if up in {"JPY", "YEN"} or re.fullmatch(r"JAPANESE\s+YEN", up):
        return "JPY"
    if s in {"¥", "￥"} or up == "JPY_OR_CNY":
        return "JPY_OR_CNY"
    if up in {"$", "DOLLAR", "DOLLARS", "DOLLAR_GENERIC"}:
        return "DOLLAR_GENERIC"

    if any(k in s_cjk for k in ("港元", "港幣", "港币")):
        return "HKD"
    if any(k in s_cjk for k in ("美元", "美金")):
        return "USD"
    if any(k in s_cjk for k in ("人民幣", "人民币")):
        return "CNY"
    if any(k in s_cjk for k in ("歐元", "欧元")):
        return "EUR"
    if any(k in s_cjk for k in ("英鎊", "英镑")):
        return "GBP"
    if any(k in s_cjk for k in ("日元", "日圓", "日圆")):
        return "JPY"
    if any(k in s_cjk for k in ("新台幣", "新台币", "台幣", "台币")):
        return "TWD"
    if any(k in s_cjk for k in ("新加坡元", "新元")):
        return "SGD"
    if any(k in s_cjk for k in ("加拿大元", "加元")):
        return "CAD"
    if any(k in s_cjk for k in ("澳元", "澳幣", "澳币")):
        return "AUD"
    return None


def normalize_currency_code(token: str | None) -> str | None:
    """Normalize a currency symbol, ISO code, or currency name into its canonical code."""
    return _parse_currency_token(token)


def merge_table_currencies(*groups: Sequence[str]) -> tuple[str, ...]:
    """Merge and refine table-currency lists, dropping generic aliases when concrete codes exist."""
    combined: list[str] = []
    for grp in groups:
        combined.extend(grp)
    return tuple(_refine_currency_list(combined))


def _classify_currency(cur: str | None, suffix: str | None = None) -> str | None:
    """Map currency prefix/symbol and optional trailing currency suffix to a canonical code."""
    c_prefix = _parse_currency_token(cur)
    c_suffix = _parse_currency_token(suffix)
    if c_prefix is None:
        return c_suffix
    if c_suffix is None:
        return c_prefix
    if c_prefix == "DOLLAR_GENERIC" and c_suffix in _DOLLAR_CURRENCIES:
        return c_suffix
    if c_prefix == "JPY_OR_CNY" and c_suffix in _YEN_YUAN_CURRENCIES:
        return c_suffix
    return c_prefix


def _refine_currency_list(codes: Sequence[str]) -> list[str]:
    """Deduplicate currency codes and drop generic aliases when concrete family members exist."""
    unique: list[str] = []
    for raw in codes:
        code = _parse_currency_token(raw)
        if code and code not in unique:
            unique.append(code)
    has_concrete_dollar = any(c in _DOLLAR_CURRENCIES for c in unique)
    has_concrete_yen_yuan = any(c in _YEN_YUAN_CURRENCIES for c in unique)
    refined: list[str] = []
    for code in unique:
        if code == "DOLLAR_GENERIC" and has_concrete_dollar:
            continue
        if code == "JPY_OR_CNY" and has_concrete_yen_yuan:
            continue
        refined.append(code)
    return refined


def _extract_currencies_from_header_body(body: str) -> list[str]:
    """Extract currency codes mentioned inside a validated table header or declaration fragment."""
    found: list[str] = []

    def _add(code: str | None) -> None:
        if code and code not in found:
            found.append(code)

    for m in _PREFIX_DOLLAR_SYM_RE.finditer(body):
        _add(_parse_currency_token(m.group("sym")))
    for m in _ISO_CODE_IN_HEADER_RE.finditer(body):
        tok = m.group("iso") or m.group("iso_upper")
        _add(_parse_currency_token(tok))
    for m in _SPELLED_CURRENCY_IN_HEADER_RE.finditer(body):
        _add(_parse_currency_token(m.group("name")))
    for m in _CJK_CURRENCY_IN_HEADER_RE.finditer(body):
        _add(_parse_currency_token(m.group("cjk")))

    if "€" in body:
        _add("EUR")
    if "£" in body:
        _add("GBP")
    if "¥" in body or "￥" in body:
        _add("JPY_OR_CNY")
    if _BARE_DOLLAR_SYM_RE.search(body):
        _add("DOLLAR_GENERIC")

    return _refine_currency_list(found)


def _classify_suffix(suffix: str | None) -> tuple[NumberScale, float, NumberUnit | None]:
    if not suffix:
        return "raw", 1.0, None
    s = suffix.strip()
    low = s.lower()

    if low in {"%", "percent", "pct", "pp", "percentage point", "percentage points"}:
        return "raw", 1.0, "percent"
    if low in {"bps", "bp", "basis point", "basis points"}:
        return "raw", 1.0, "bps"
    if low == "x":
        return "raw", 1.0, "ratio"
    if low in {"k", "thousand", "thousands", "'000", "’000", "000", "000s"} or s in {"千", "千元"}:
        return "thousand", 1e3, None
    if low in {"m", "mm", "mn", "mln", "mil", "million", "millions"} or s in {"百萬", "百万"}:
        return "million", 1e6, None
    if low in {"b", "bn", "bln", "bil", "billion", "billions"} or s in {"十億", "十亿"}:
        return "billion", 1e9, None
    if low in {"t", "tn", "tril", "trillion", "trillions"} or s in {"兆", "兆元", "萬億", "万亿"}:
        return "trillion", 1e12, None
    if s in {"萬", "万", "萬元", "万元"}:
        return "ten_thousand", 1e4, None
    if s in {"億", "亿", "億元", "亿元"}:
        return "hundred_million", 1e8, None
    return "raw", 1.0, None


def extract_parsed_numbers(text: str) -> list[ParsedNumber]:
    """Extract numbers along with currency code, percent/bps/ratio unit, and K/M/B/T/CJK scale."""
    src = text or ""
    out: list[ParsedNumber] = []
    for match in _PARSED_NUM_RE.finditer(src):
        if match.group("acct") is not None:
            raw_num = match.group("anum")
            cur = match.group("acur")
            suf = match.group("ausuf") or match.group("assuf")
            tcur = match.group("atcur")
            is_acct = True
            is_negative = True
        else:
            raw_num = match.group("num")
            cur = match.group("cur")
            suf = match.group("usuf") or match.group("ssuf")
            tcur = match.group("tcur")
            is_acct = False
            is_negative = bool(match.group("sign1") or match.group("sign2"))

        try:
            val = float(raw_num.replace(",", ""))
        except ValueError:
            continue

        scale, mult, suf_unit = _classify_suffix(suf)

        # Guard against calendar year modifying a spelled-out currency (e.g., "in 2025 U.S. dollars")
        raw_text = match.group(0)
        end_pos = match.end()
        if (
            not is_acct
            and cur is None
            and suf is None
            and tcur is not None
            and "." not in raw_num
            and "," not in raw_num
            and 1990.0 <= val <= 2035.0
            and _SPELLED_CURRENCY_WORD_RE.search(tcur)
        ):
            tcur = None
            raw_text = raw_num
            end_pos = match.start("num") + len(raw_num)

        ccy = _classify_currency(cur, tcur)

        # Distinguish inline parenthetical unit/scale restatements of an immediately preceding
        # positive amount (e.g. "$76,441 million ($76.44 billion)") from accounting negatives.
        if (
            is_acct
            and out
            and out[-1].raw_value > 0
            and src[out[-1].end : match.start()] in {" ", "\u00a0"}
            and out[-1].unit in {"currency", "none"}
            and abs(val * mult - out[-1].normalized_value)
            <= max(0.05 * mult, max(val * mult, out[-1].normalized_value) * 0.02)
            and currencies_compatible(ccy, out[-1].currency_code)
        ):
            is_negative = False

        # Distinguish range dashes / binary subtraction ("10% - 15%", "$10B - $20B", "76.4 - 66.4")
        # from unary negative signs ("-2.5%", "| -1,646 |", "76,441  -1,646").
        if not is_acct and match.group("sign1") and not match.group("sign2") and out:
            gap = src[out[-1].end : match.start()]
            after_sign = src[match.end("sign1") : match.start("num")]
            if (gap == "" and not after_sign.strip()) or (
                gap in {" ", "\u00a0"} and after_sign[:1] in {" ", "\u00a0"}
            ):
                is_negative = False

        if is_negative:
            val = -abs(val)

        if suf_unit is not None:
            unit: NumberUnit = suf_unit
            ccy = None
        elif cur or tcur:
            unit = "currency"
        else:
            unit = "none"

        out.append(
            ParsedNumber(
                raw_text=raw_text,
                raw_value=val,
                scale=scale,
                multiplier=mult,
                normalized_value=val * mult,
                unit=unit,
                has_explicit_scale=(mult != 1.0),
                start=match.start(),
                end=end_pos,
                currency_code=ccy,
            )
        )
    return out


def detect_table_unit_scales(text: str) -> list[tuple[NumberScale, float]]:
    """Detect explicit table/excerpt unit-scale headers such as ``(In millions)`` or ``Units: $B``.

    Designed for high precision so ordinary prose like ``"$59.3 billion"`` or
    ``"in millions of users"`` never triggers a false table scale.
    """
    if not text:
        return []
    found: list[tuple[NumberScale, float]] = []
    seen: set[NumberScale] = set()

    def _add_token(tok: str | None) -> None:
        if not tok:
            return
        scale, mult, _unit = _classify_suffix(tok)
        if mult != 1.0 and scale not in seen:
            seen.add(scale)
            found.append((scale, mult))

    # 1. Parenthetical unit declarations (excluding parenthetical dollar/numeric values)
    for m in _PAREN_SEGMENT_RE.finditer(text):
        inner = m.group(1)
        if _NON_CURRENCY_OF_RE.search(inner):
            continue
        stripped_000 = _THOUSANDS_APOSTROPHE_RE.sub("", inner)
        if _ANY_DIGIT_RE.search(stripped_000):
            # Parenthetical contains an actual numeric figure like "($12.4 billion)" -> skip
            continue
        if _THOUSANDS_APOSTROPHE_RE.search(inner):
            _add_token("'000")
            continue
        if cm := _PAREN_CURRENCY_SHORT_RE.search(inner):
            _add_token(cm.group("tok"))
            continue
        if om := _PAREN_ONLY_SCALE_RE.match(inner):
            _add_token(om.group("tok"))
            continue
        if re.search(
            rf"\b(?:in|units?|amounts?|figures?|values?|dollars?|{_ISO_CODES_CI})\b",
            inner,
            re.IGNORECASE,
        ) and (wm := _PAREN_WORD_SCALE_RE.search(inner)):
            _add_token(wm.group("tok"))

    # 2. Explicit non-parenthetical unit declarations ("Units: $B", "Amounts in millions")
    for m in _EXPLICIT_UNIT_DECL_RE.finditer(text):
        _add_token(m.group("tok"))

    for m in _IN_SCALE_CURRENCY_RE.finditer(text):
        _add_token(m.group("tok"))

    # 3. CJK unit declarations ("單位：百萬港元", "(億元)")
    for m in _CJK_UNIT_DECL_RE.finditer(text):
        _add_token(m.group("cjk"))
    for m in _CJK_PAREN_UNIT_RE.finditer(text):
        _add_token(m.group("cjk"))

    return found


def detect_table_currencies(text: str) -> list[str]:
    """Detect explicit currency declarations in table headers and parentheticals.

    Examples: ``USD ($)``, ``(in millions of US dollars)``, ``(HK$ in millions)``,
    ``(HKD millions)``, ``(GBP thousands)``, ``(EUR billions)``, ``(£ in millions)``,
    ``(人民幣億元)``, ``(港元)``, ``(美元)``.
    """
    if not text:
        return []
    found: list[str] = []

    # 1. Explicit ISO + symbol headers such as "USD ($)", "HKD (HK$)", "GBP (£)"
    for m in _ISO_SYMBOL_HEADER_RE.finditer(text):
        code = _parse_currency_token(m.group("iso"))
        if code:
            found.append(code)

    # 2. Parenthetical currency/unit headers (skipping parenthetical numeric figures)
    for m in _PAREN_CURRENCY_SEGMENT_RE.finditer(text):
        inner = m.group(1)
        if _NON_CURRENCY_OF_RE.search(inner):
            continue
        stripped_000 = _THOUSANDS_APOSTROPHE_RE.sub("", inner)
        if _ANY_DIGIT_RE.search(stripped_000):
            continue
        found.extend(_extract_currencies_from_header_body(inner))

    # 3. Explicit non-parenthetical declarations ("Units: HK$M", "Currency: EUR", "in millions of US dollars")
    for m in _EXPLICIT_CURRENCY_DECL_RE.finditer(text):
        body = m.group("body")
        stripped_000 = _THOUSANDS_APOSTROPHE_RE.sub("", body)
        if _ANY_DIGIT_RE.search(stripped_000):
            # Stop before numeric values so prose after "reported in 2026: $50M" doesn't leak
            body = _ANY_DIGIT_RE.split(body, maxsplit=1)[0]
        found.extend(_extract_currencies_from_header_body(body))

    for m in _IN_SCALE_OF_CURRENCY_RE.finditer(text):
        body = m.group("body")
        if not _NON_CURRENCY_OF_RE.search(body):
            found.extend(_extract_currencies_from_header_body(body))

    # 4. CJK explicit unit/currency declarations ("單位：百萬港元", "幣種：人民幣")
    for m in _CJK_CURRENCY_DECL_RE.finditer(text):
        found.extend(_extract_currencies_from_header_body(m.group("body")))

    return _refine_currency_list(found)


def _pair_currencies_compatible(c1: str, c2: str) -> bool:
    if c1 == c2:
        return True
    if c1 == "DOLLAR_GENERIC" and c2 in _DOLLAR_CURRENCIES:
        return True
    if c2 == "DOLLAR_GENERIC" and c1 in _DOLLAR_CURRENCIES:
        return True
    if c1 == "JPY_OR_CNY" and c2 in _YEN_YUAN_CURRENCIES:
        return True
    return c2 == "JPY_OR_CNY" and c1 in _YEN_YUAN_CURRENCIES


def _candidate_currencies(
    ccy: str | None,
    table_currencies: Sequence[str],
) -> tuple[str, ...]:
    norm_ccy = _parse_currency_token(ccy)
    refined_tbl = _refine_currency_list(table_currencies)
    concrete_dollars = [c for c in refined_tbl if c in _DOLLAR_CURRENCIES]
    concrete_yen_yuan = [c for c in refined_tbl if c in _YEN_YUAN_CURRENCIES]

    if norm_ccy is None:
        return tuple(refined_tbl)
    if norm_ccy == "DOLLAR_GENERIC":
        if len(concrete_dollars) == 1:
            return (concrete_dollars[0],)
        return ("DOLLAR_GENERIC",)
    if norm_ccy == "JPY_OR_CNY":
        if len(concrete_yen_yuan) == 1:
            return (concrete_yen_yuan[0],)
        return ("JPY_OR_CNY",)
    return (norm_ccy,)


def currencies_compatible(
    claim_ccy: str | None,
    evidence_ccy: str | None,
    *,
    claim_table_currencies: Sequence[str] = (),
    evidence_table_currencies: Sequence[str] = (),
) -> bool:
    """Return True if claim and evidence currencies are compatible (with table inheritance)."""
    claim_cands = _candidate_currencies(claim_ccy, claim_table_currencies)
    evidence_cands = _candidate_currencies(evidence_ccy, evidence_table_currencies)
    if not claim_cands or not evidence_cands:
        return True
    return any(_pair_currencies_compatible(c, e) for c in claim_cands for e in evidence_cands)


def detect_negative_polarity(text: str, start: int, end: int, window: int = 48) -> bool:
    """Return True if local context around ``text[start:end]`` conveys negative financial polarity."""
    if not text:
        return False
    n = len(text)
    s = max(0, min(start, n))
    e = max(s, min(end, n))

    # Left context: truncate at the rightmost clause/sentence boundary
    left = text[max(0, s - window) : s]
    left_boundaries = list(_CLAUSE_BOUNDARY_RE.finditer(left))
    if left_boundaries:
        left = left[left_boundaries[-1].end() :]
    left_masked = _BIPOLAR_HEADER_RE.sub(lambda m: " " * len(m.group(0)), left)

    # Check negative entity/state cues in left context (e.g., "net loss of $1,646M")
    entity_matches = list(_NEG_ENTITY_CUE_RE.finditer(left_masked))
    if entity_matches:
        cue = entity_matches[-1]
        if not _NEGATED_PREFIX_RE.search(left_masked[: cue.start()]):
            between = left_masked[cue.end() :]
            if not _POS_OVERRIDE_CUE_RE.search(between):
                intervening = extract_parsed_numbers(between)
                if not intervening or _SIMPLE_LIST_JOIN_RE.match(between[intervening[-1].end :]):
                    return True

    # Check directional decline cues in left context (e.g., "margin declined 2.5%")
    dir_matches = list(_NEG_DIRECTIONAL_CUE_RE.finditer(left_masked))
    if dir_matches:
        cue = dir_matches[-1]
        if not _NEGATED_PREFIX_RE.search(left_masked[: cue.start()]):
            between = left_masked[cue.end() :]
            if (
                not _POS_OVERRIDE_CUE_RE.search(between)
                and not _LEVEL_PREP_RE.search(between)
                and not _ANY_DIGIT_RE.search(between)
            ):
                return True

    # Right context: immediate post-modifier only (e.g., "$1,646M net loss", "2.5% decline", "18% lower")
    right = text[e : min(n, e + min(window, 32))]
    right_boundary = _RIGHT_BOUNDARY_RE.search(right)
    if right_boundary:
        right = right[: right_boundary.start()]
    right_masked = _BIPOLAR_HEADER_RE.sub(lambda m: " " * len(m.group(0)), right)

    post_match = _RIGHT_POST_NEG_CUE_RE.search(right_masked)
    if post_match:
        before_post = right_masked[: post_match.start()]
        after_post = text[e + post_match.end() : min(n, e + post_match.end() + 16)]
        if (
            not _ANY_DIGIT_RE.search(before_post)
            and not _NEGATED_PREFIX_RE.search(before_post)
            and not _POS_OVERRIDE_CUE_RE.search(before_post)
            and not _FOLLOWING_NUMBER_RE.match(after_post)
        ):
            return True

    return False


def signs_compatible(
    claim: ParsedNumber,
    evidence: ParsedNumber,
    *,
    claim_neg_ctx: bool = False,
    evidence_neg_ctx: bool = False,
) -> bool:
    """Return True if claim and evidence agree in financial sign (skipping near-zero values)."""
    if abs(claim.raw_value) <= 1e-9 or abs(evidence.raw_value) <= 1e-9:
        return True
    claim_is_neg = (claim.raw_value < 0) or claim_neg_ctx
    ev_is_neg = (evidence.raw_value < 0) or evidence_neg_ctx
    return claim_is_neg == ev_is_neg


def detect_label_unit_and_scale(
    label: str,
) -> tuple[NumberScale | None, float | None, NumberUnit | None]:
    """Infer explicit scale and/or unit constraints from a ``CalculationRecord.label``."""
    if not label:
        return None, None, None
    if _LABEL_BPS_RE.search(label):
        return None, None, "bps"
    if _LABEL_PCT_RE.search(label):
        return None, None, "percent"

    table_scales = detect_table_unit_scales(label)
    if table_scales:
        scale, mult = table_scales[0]
        return scale, mult, "currency"

    if m := _LABEL_SCALE_RE.search(label):
        tok = m.group("tok") or m.group("word")
        scale, mult, _u = _classify_suffix(tok)
        if mult != 1.0:
            return scale, mult, "currency"

    return None, None, None


def is_substantive_financial_number(parsed: ParsedNumber, text: str) -> bool:
    """Return True if ``parsed`` is a substantive financial claim rather than a year/code/ordinal."""
    if parsed.unit != "none" or parsed.has_explicit_scale:
        return True

    raw = parsed.raw_text
    has_sep = "." in raw or "," in raw
    val = parsed.raw_value
    abs_val = abs(val)

    if not has_sep:
        # Plain calendar years (1990..2035) and tiny plain integers (< 10)
        if 1990.0 <= val <= 2035.0:
            return False
        if abs_val < 10.0:
            return False

        before = text[: parsed.start]
        after = text[parsed.end :]

        # Regulatory/form/hyphenated codes (e.g., 10-K, 20-F, OR-2, ISO-20022)
        if _HYPHEN_CODE_BEFORE_RE.search(before) or _HYPHEN_CODE_AFTER_RE.search(after):
            return False

        # Section/Note/Slide/Page/Pillar/Tier identifiers (e.g., "Note 14", "Item 7")
        if _LEADING_IDENTIFIER_RE.search(before):
            return False

        # Calendar day-of-month adjacent to a month name (e.g., "July 29, 2026")
        if 1.0 <= val <= 31.0 and (
            _MONTH_BEFORE_RE.search(before) or _MONTH_AFTER_RE.search(after)
        ):
            return False

    return True


def _base_abs_tol(raw_value: float, abs_tol: float) -> float:
    return 0.005 if abs(raw_value) < 1.0 else abs_tol


def numbers_match(
    claim: ParsedNumber,
    evidence: ParsedNumber,
    *,
    evidence_table_scales: Sequence[tuple[NumberScale, float]] = (),
    claim_table_scales: Sequence[tuple[NumberScale, float]] = (),
    evidence_table_currencies: Sequence[str] = (),
    claim_table_currencies: Sequence[str] = (),
    claim_neg_ctx: bool = False,
    evidence_neg_ctx: bool = False,
    check_sign: bool = True,
    check_currency: bool = True,
    rel_tol: float = 0.002,
    abs_tol: float = 0.05,
) -> bool:
    """Return True if ``claim`` is mathematically grounded by ``evidence`` with scale/currency/sign fidelity."""
    if check_sign and not signs_compatible(
        claim,
        evidence,
        claim_neg_ctx=claim_neg_ctx,
        evidence_neg_ctx=evidence_neg_ctx,
    ):
        return False

    c_raw = abs(claim.raw_value)
    e_raw = abs(evidence.raw_value)
    base_abs = _base_abs_tol(c_raw, abs_tol)

    # 1. Percent claims
    if claim.unit == "percent":
        tol = max(base_abs, c_raw * rel_tol)
        if evidence.unit == "bps":
            return abs((e_raw / 100.0) - c_raw) <= tol
        if evidence.unit in {"percent", "none"} and not evidence.has_explicit_scale:
            return abs(e_raw - c_raw) <= tol
        return False

    # 2. Basis-point claims
    if claim.unit == "bps":
        tol = max(0.5, c_raw * rel_tol)
        if evidence.unit == "percent":
            return abs((e_raw * 100.0) - c_raw) <= tol
        if evidence.unit in {"bps", "none"} and not evidence.has_explicit_scale:
            return abs(e_raw - c_raw) <= tol
        return False

    # 3. Ratio / multiple claims (e.g., 12.5x)
    if claim.unit == "ratio":
        tol = max(base_abs, c_raw * rel_tol)
        if evidence.unit in {"ratio", "none"} and not evidence.has_explicit_scale:
            return abs(e_raw - c_raw) <= tol
        return False

    # 4. Currency and plain numeric claims cannot match percent / bps / ratio
    if evidence.unit in {"percent", "bps", "ratio"}:
        return False

    if check_currency and not currencies_compatible(
        claim.currency_code,
        evidence.currency_code,
        claim_table_currencies=claim_table_currencies,
        evidence_table_currencies=evidence_table_currencies,
    ):
        return False

    # Build candidate (magnitude, effective_multiplier) pairs for claim and evidence
    claim_candidates: list[tuple[float, float]] = [(abs(claim.normalized_value), claim.multiplier)]
    if not claim.has_explicit_scale and claim_table_scales:
        for _scale, mult in claim_table_scales:
            claim_candidates.append((c_raw * mult, mult))

    evidence_candidates: list[float] = [abs(evidence.normalized_value)]
    if not evidence.has_explicit_scale and evidence_table_scales:
        for _scale, mult in evidence_table_scales:
            evidence_candidates.append(e_raw * mult)

    for c_val, c_mult in claim_candidates:
        for e_val in evidence_candidates:
            tol = max(base_abs * c_mult, max(c_val, e_val) * rel_tol)
            if abs(c_val - e_val) <= tol:
                return True
    return False
