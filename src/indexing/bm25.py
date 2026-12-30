"""Stateless feature-hashed BM25F sparse encoder with financial & bilingual CJK tokenization.

Designed for Qdrant sparse vectors configured with ``Modifier.IDF``:
- Deterministic ``uint32`` term hashing (BLAKE2b-32) guarantees token IDs never drift across
  incremental ``reset=False`` ingestion runs.
- Document vectors emit saturated BM25F TF + document-length normalization (combining body
  and title/section pseudo-TF *before* saturation so title weights stay bounded ``< k1 + 1``
  and never inflate body ``dl``) without client-side IDF multiplication; query vectors emit
  pure TF weights so Qdrant ``Modifier.IDF`` applies exact global corpus IDF once at query time.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from src.indexing.synonym_registry import FinancialSynonymRegistry

# Expanded Traditional -> Simplified CJK financial, accounting, banking & regulatory mapping.
_TRAD_TO_SIMP_MAP: dict[str, str] = {
    "銀": "银",
    "資": "资",
    "產": "产",
    "監": "监",
    "貸": "贷",
    "險": "险",
    "業": "业",
    "務": "务",
    "計": "计",
    "報": "报",
    "債": "债",
    "權": "权",
    "匯": "汇",
    "淨": "净",
    "額": "额",
    "潤": "润",
    "稅": "税",
    "會": "会",
    "經": "经",
    "濟": "济",
    "國": "国",
    "際": "际",
    "準": "准",
    "備": "备",
    "壓": "压",
    "測": "测",
    "試": "试",
    "動": "动",
    "轉": "转",
    "換": "换",
    "儲": "储",
    "發": "发",
    "條": "条",
    "規": "规",
    "則": "则",
    "機": "机",
    "構": "构",
    "評": "评",
    "級": "级",
    "風": "风",
    "質": "质",
    "總": "总",
    "億": "亿",
    "萬": "万",
    "幣": "币",
    "證": "证",
    "託": "托",
    "審": "审",
    "帳": "帐",
    "戶": "户",
    "銷": "销",
    "營": "营",
    "長": "长",
    "減": "减",
    "損": "损",
    "現": "现",
    "買": "买",
    "賣": "卖",
    "價": "价",
    "開": "开",
    "關": "关",
    "體": "体",
    "與": "与",
    "為": "为",
    "對": "对",
    "於": "于",
    "從": "从",
    "進": "进",
    "運": "运",
    "達": "达",
    "過": "过",
    "當": "当",
    "應": "应",
    "該": "该",
    "點": "点",
    "數": "数",
    "據": "据",
    "統": "统",
    "項": "项",
    "類": "类",
    "區": "区",
    "無": "无",
    "實": "实",
    "標": "标",
    "範": "范",
    "圍": "围",
    "續": "续",
    "約": "约",
    "專": "专",
    "門": "门",
    "電": "电",
    "腦": "脑",
    "網": "网",
    "絡": "络",
    "雲": "云",
    "財": "财",
    "庫": "库",
    "東": "东",
    "執": "执",
    "處": "处",
    "罰": "罚",
    "違": "违",
    "紀": "纪",
    "錄": "录",
    "檔": "档",
    "頁": "页",
    "圖": "图",
    "說": "说",
    "書": "书",
    "認": "认",
    "識": "识",
    "協": "协",
    "議": "议",
    "簽": "签",
    "擔": "担",
    "樓": "楼",
    "漲": "涨",
    "穩": "稳",
    "強": "强",
    "勁": "劲",
    "聯": "联",
    "虧": "亏",
    "償": "偿",
    "還": "还",
    "擴": "扩",
    "單": "单",
    "雙": "双",
    "僅": "仅",
    "優": "优",
    "擇": "择",
    "歷": "历",
    "預": "预",
    "績": "绩",
    "餘": "余",
    "撥": "拨",
    "結": "结",
    "併": "并",
    "購": "购",
    "組": "组",
    "盤": "盘",
    "導": "导",
    "聲": "声",
    "綜": "综",
    "變": "变",
    "負": "负",
    "獨": "独",
    "決": "决",
    "紅": "红",
    "選": "选",
    "槓": "杠",
    "桿": "杆",
    "適": "适",
    "蓋": "盖",
    "舊": "旧",
    "攤": "摊",
    "譽": "誉",
    "貨": "货",
    "遞": "递",
    "歸": "归",
    "屬": "属",
    "釋": "释",
    "別": "别",
    "係": "系",
    "諾": "诺",
    "後": "后",
    "註": "注",
    "見": "见",
    "師": "师",
    "內": "内",
    "員": "员",
    "錢": "钱",
    "擊": "击",
    "脹": "胀",
    "緊": "紧",
    "縮": "缩",
    "寬": "宽",
    "鬆": "松",
    "兌": "兑",
    "沖": "冲",
    "倉": "仓",
    "斬": "斩",
    "記": "记",
    "薦": "荐",
    "憑": "凭",
    "遠": "远",
    "復": "复",
    "週": "周",
    "廠": "厂",
    "廣": "广",
    "護": "护",
    "華": "华",
    "灣": "湾",
    "滬": "沪",
    "臺": "台",
    "歐": "欧",
    "亞": "亚",
    "銖": "铢",
    "鎊": "镑",
    "圓": "圆",
    "參": "参",
    "補": "补",
    "貼": "贴",
    "獎": "奖",
    "勵": "励",
    "訴": "诉",
    "訟": "讼",
    "調": "调",
    "懲": "惩",
    "毀": "毁",
    "隱": "隐",
    "鎖": "锁",
    "鏈": "链",
    "塊": "块",
    "礦": "矿",
    "節": "节",
    "創": "创",
    "納": "纳",
    "紐": "纽",
    "倫": "伦",
    "蘇": "苏",
    "蘭": "兰",
    "檢": "检",
    "驗": "验",
    "確": "确",
    "終": "终",
    "暫": "暂",
    "緩": "缓",
    "遲": "迟",
    "滯": "滞",
    "繳": "缴",
    "費": "费",
    "傭": "佣",
    "訂": "订",
    "細": "细",
    "辦": "办",
    "戰": "战",
    "劃": "划",
    "樣": "样",
    "佈": "布",
    "異": "异",
    "趨": "趋",
    "勢": "势",
    "環": "环",
    "極": "极",
    "檻": "槛",
    "閥": "阀",
    "頭": "头",
    "場": "场",
    "氣": "气",
    "綠": "绿",
    "賬": "账",
    "彙": "汇",
    "觸": "触",
    "製": "制",
    "採": "采",
    "繫": "系",
    "櫃": "柜",
    "裡": "里",
    "衛": "卫",
}
_TRAD_TO_SIMP = str.maketrans({k: v for k, v in _TRAD_TO_SIMP_MAP.items() if k != v})

_CITATION_HEADER_LINE_RE = re.compile(r"^\[[^\]\n]{1,260}\]\n")

_COMPOUND_NUM_RE = re.compile(
    r"\b(tier|pillar|basel|stage|scope|note|level|chapter|section|part|schedule|form|rule|article|item|phase)"
    r"[\s\-]+(\d{1,3}(?:/\d{1,3})*)\b",
    re.IGNORECASE,
)
_BASEL_ROMAN_RE = re.compile(r"\bbasel[\s\-]+(iii|ii)\b", re.IGNORECASE)
_ROMAN_TO_DIGIT = {"ii": "2", "iii": "3"}

# Written-out financial scale/unit phrases -> canonical short tokens (e.g. "59.3 billion" -> "59.3b")
_WRITTEN_SCALE_RE = re.compile(
    r"(?P<cur>[$€£¥])?(?P<num>\d[\d,]*(?:\.\d+)?)\s+"
    r"(?P<unit>thousand|million|billion|trillion|basis\s+points?|bps|percent(?:age\s+points?)?)\b",
    re.IGNORECASE,
)
_WRITTEN_SCALE_SUFFIX: dict[str, str] = {
    "thousand": "k",
    "million": "m",
    "billion": "b",
    "trillion": "t",
}

# Curated high-signal English financial/regulatory phrase bigrams
_FINANCIAL_PHRASE_BIGRAMS: frozenset[tuple[str, str]] = frozenset(
    {
        ("operating", "income"),
        ("operating", "margin"),
        ("operating", "cash"),
        ("net", "income"),
        ("net", "inflows"),
        ("net", "revenue"),
        ("gross", "margin"),
        ("gross", "profit"),
        ("cash", "flow"),
        ("cash", "flows"),
        ("balance", "sheet"),
        ("income", "statement"),
        ("income", "statements"),
        ("capital", "adequacy"),
        ("capital", "expenditures"),
        ("capital", "buffer"),
        ("stress", "test"),
        ("stress", "testing"),
        ("credit", "risk"),
        ("liquidity", "risk"),
        ("liquidity", "coverage"),
        ("operational", "resilience"),
        ("climate", "risk"),
        ("transition", "planning"),
        ("interest", "rate"),
        ("monetary", "base"),
        ("monetary", "policy"),
        ("currency", "board"),
        ("exchange", "fund"),
        ("backing", "assets"),
        ("liquid", "assets"),
        ("diluted", "eps"),
        ("share", "repurchases"),
        ("quarterly", "dividends"),
        ("foreign", "exchange"),
        ("foreign", "currency"),
        ("risk", "weighted"),
        ("common", "equity"),
        ("loan", "loss"),
        ("loan", "value"),
        ("residential", "mortgage"),
        ("corporate", "governance"),
        ("financial", "stability"),
        ("financial", "sanctions"),
        ("intelligent", "cloud"),
        ("microsoft", "cloud"),
        ("assets", "management"),
        ("performance", "obligations"),
    }
)

# Ordered most-specific -> least-specific so currency amounts, percentages, acronyms, and
# hyphenated regulatory/filing codes stay intact before falling back to generic words/numbers.
_EN_TOKEN_RE = re.compile(
    r"[$€£¥]\d[\d,]*(?:\.\d+)?(?:[kmbt](?![a-z0-9])|%)?"
    r"|\d[\d,]*(?:\.\d+)?(?:%|[kmbt](?![a-z0-9\-]))"
    r"|[a-z0-9]+(?:[&/][a-z0-9]+)+"
    r"|[a-z0-9]+(?:-[a-z0-9]+)+"
    r"|\d[\d,]*(?:\.\d+)?(?![a-z])"
    r"|[a-z0-9][a-z0-9_.]*"
)
_CJK_SEQ_RE = re.compile(r"[\u4e00-\u9fff]+")

_STOPWORDS = frozenset(
    {
        "the",
        "and",
        "for",
        "that",
        "this",
        "with",
        "are",
        "was",
        "were",
        "from",
        "have",
        "has",
        "had",
        "not",
        "but",
        "its",
        "our",
        "their",
        "which",
        "will",
        "would",
        "been",
        "also",
        "into",
        "than",
        "more",
        "about",
    }
)
_VOWELS = frozenset("aeiou")


def _light_stem(word: str) -> str | None:
    """Dependency-free light English inflection stemmer for alphabetic words (len >= 5)."""
    if len(word) < 5 or not (word.isascii() and word.isalpha()) or word in _STOPWORDS:
        return None

    # Plural/inflection -ies and consonant + -y -> shared -i root (companies & company -> compani)
    if word.endswith("ies") and len(word) >= 5:
        return f"{word[:-3]}i"
    if word.endswith("ied") and len(word) >= 5:
        return f"{word[:-3]}i"
    if word.endswith("y") and word[-2] not in _VOWELS:
        return f"{word[:-1]}i"

    # Present participle -ing (operating -> operat, banking -> bank, running -> run)
    if word.endswith("ing") and len(word) >= 6:
        stem = word[:-3]
        if len(stem) >= 4 and stem[-1] == stem[-2] and stem[-1] not in "lsz":
            stem = stem[:-1]
        return stem if len(stem) >= 3 else None

    # Past tense -ed (acquired -> acquir, reported -> report, stopped -> stop)
    if word.endswith("ed") and len(word) >= 5:
        stem = word[:-2]
        if len(stem) >= 4 and stem[-1] == stem[-2] and stem[-1] not in "lsz":
            stem = stem[:-1]
        return stem if len(stem) >= 3 else None

    # Plurals (-sses, -ches/-shes/-xes/-zes, and regular -s excluding -ss/-us/-is)
    if word.endswith("sses") and len(word) >= 6:
        return word[:-2]
    if word.endswith(("ches", "shes", "xes", "zes")) and len(word) >= 5:
        return word[:-2]
    if word.endswith("s") and not word.endswith(("ss", "us", "is", "ness", "less")):
        return word[:-1]

    return None


def _emit_word_and_stem(word: str, out: list[tuple[str, bool]]) -> None:
    cleaned = word.strip("._")
    if len(cleaned) < 2 or cleaned in _STOPWORDS:
        return
    out.append((cleaned, False))
    stem = _light_stem(cleaned)
    if stem and stem != cleaned and len(stem) >= 3 and stem not in _STOPWORDS:
        out.append((stem, True))


def strip_citation_prefix(text: str) -> str:
    """Strip the chunker's leading ``[Title | Company | ...]\\n`` line when title boost is active."""
    stripped = _CITATION_HEADER_LINE_RE.sub("", text, count=1)
    return stripped if stripped.strip() else text


def tokenize_for_bm25_detailed(text: str) -> list[tuple[str, str]]:
    """Tokenize text into ``(token, kind)`` pairs where ``kind in {'surface', 'stem', 'bigram'}``."""
    if not text:
        return []

    normalized = text.translate(_TRAD_TO_SIMP)
    lower = normalized.lower()
    tokens: list[tuple[str, str]] = []

    # 1. Compound financial/regulatory numeric phrases (Tier 1, Pillar 2, Basel 3, Note 14, Scope 1/2/3)
    for kw, nums_blob in _COMPOUND_NUM_RE.findall(lower):
        for num in nums_blob.split("/"):
            tokens.append((f"{kw}_{num}", "surface"))
            tokens.append((f"{kw}{num}", "surface"))
    for roman in _BASEL_ROMAN_RE.findall(lower):
        digit = _ROMAN_TO_DIGIT[roman]
        tokens.append((f"basel_{digit}", "surface"))
        tokens.append((f"basel{digit}", "surface"))

    # 1b. Written-out financial scales & units ("$59.3 billion" -> "$59.3b", "59.3b"; "250 basis points" -> "250bps", "2.5%")
    for m in _WRITTEN_SCALE_RE.finditer(lower):
        cur = m.group("cur") or ""
        num = m.group("num").replace(",", "")
        unit_raw = " ".join(m.group("unit").split())
        if unit_raw in _WRITTEN_SCALE_SUFFIX:
            sfx = _WRITTEN_SCALE_SUFFIX[unit_raw]
            tokens.append((f"{num}{sfx}", "surface"))
            if cur:
                tokens.append((f"{cur}{num}{sfx}", "surface"))
        elif unit_raw.startswith("basis") or unit_raw == "bps":
            tokens.append((f"{num}bps", "surface"))
            try:
                pct = round(float(num) / 100.0, 4)
                pct_str = f"{pct:g}%"
                tokens.append((pct_str, "surface"))
            except ValueError:
                pass
        elif unit_raw.startswith("percent"):
            tokens.append((f"{num}%", "surface"))

    # 2. English, financial magnitudes, percentages, acronyms & hyphenated filing/regulatory codes
    alpha_words: list[str] = []
    for raw in _EN_TOKEN_RE.findall(lower):
        first = raw[0]

        # Currency + optional comma/decimal/scale/percent: $59.3B, $90.0m, $1,250, $90.0
        if first in "$€£¥":
            rest = raw[1:].replace(",", "")
            if rest.endswith("%"):
                num = rest[:-1]
                tokens.append((f"{first}{rest}", "surface"))
                tokens.append((rest, "surface"))
                if num:
                    tokens.append((num, "surface"))
            elif rest[-1] in "kmbt":
                num = rest[:-1]
                tokens.append((f"{first}{rest}", "surface"))
                tokens.append((rest, "surface"))
                if num:
                    tokens.append((f"{first}{num}", "surface"))
                    tokens.append((num, "surface"))
            else:
                tokens.append((f"{first}{rest}", "surface"))
                if rest:
                    tokens.append((rest, "surface"))
            continue

        # Percentages & bare scale magnitudes: 27%, 14.5%, 59.3B, 10K
        if first.isdigit() and raw[-1] in "%kmbt" and "-" not in raw and "/" not in raw:
            clean = raw.replace(",", "")
            num = clean[:-1]
            tokens.append((clean, "surface"))
            if num and (raw[-1] == "%" or len(num) >= 2 or "." in num):
                tokens.append((num, "surface"))
            continue

        # Ampersand & slash financial acronyms: r&d, m&a, s&p, p&l, q&a, p/e, d/e, ev/ebitda
        if "&" in raw and "/" not in raw:
            tokens.append((raw, "surface"))
            for part in raw.split("&"):
                if len(part) >= 3:
                    tmp: list[tuple[str, bool]] = []
                    _emit_word_and_stem(part, tmp)
                    tokens.extend((t, "stem" if is_s else "surface") for t, is_s in tmp)
            continue

        if "/" in raw:
            parts = [p for p in raw.split("/") if p]
            if len(raw) <= 16 and not all(p.isdigit() for p in parts):
                tokens.append((raw, "surface"))
            for part in parts:
                tmp = []
                _emit_word_and_stem(part, tmp)
                tokens.extend((t, "stem" if is_s else "surface") for t, is_s in tmp)
            continue

        # Hyphenated regulatory/filing codes & terms: ca-g-5, or-2, lm-2, cg-1, 10-k, 10-q, non-gaap
        if "-" in raw:
            parts = [p for p in raw.split("-") if p]
            tokens.append((raw, "surface"))
            joined = "".join(parts)
            if 2 <= len(joined) <= 16 and joined != raw and not all(p.isdigit() for p in parts):
                tokens.append((joined, "surface"))
            for part in parts:
                tmp = []
                _emit_word_and_stem(part, tmp)
                tokens.extend((t, "stem" if is_s else "surface") for t, is_s in tmp)
                if part.isalpha() and part not in _STOPWORDS:
                    alpha_words.append(part)
            if len(parts) > 2:
                for i in range(len(parts) - 1):
                    if len(parts[i]) == 1 and parts[i].isalpha() and parts[i + 1].isdigit():
                        tokens.append((f"{parts[i]}{parts[i + 1]}", "surface"))
            continue

        # Plain / comma / decimal numbers: 1,250 -> 1250, 59.3 -> 59.3
        if first.isdigit() and all(ch.isdigit() or ch in ",." for ch in raw):
            clean = raw.replace(",", "").strip(".")
            if len(clean) >= 2:
                tokens.append((clean, "surface"))
            continue

        # Standard words / identifiers (surface + light stem)
        cleaned = raw.strip("._")
        if cleaned.isalpha() and len(cleaned) >= 2 and cleaned not in _STOPWORDS:
            alpha_words.append(cleaned)
        tmp = []
        _emit_word_and_stem(raw, tmp)
        tokens.extend((t, "stem" if is_s else "surface") for t, is_s in tmp)

    # 2b. Selective financial phrase bigrams across consecutive non-stopword English words
    for i in range(len(alpha_words) - 1):
        pair = (alpha_words[i], alpha_words[i + 1])
        if pair in _FINANCIAL_PHRASE_BIGRAMS:
            tokens.append((f"{pair[0]}_{pair[1]}", "bigram"))

    # 3. CJK unigrams AND bigrams after Traditional->Simplified normalization
    for seq in _CJK_SEQ_RE.findall(normalized):
        for ch in seq:
            tokens.append((ch, "surface"))
        for i in range(len(seq) - 1):
            tokens.append((seq[i : i + 2], "surface"))

    return tokens


def tokenize_for_bm25_typed(text: str) -> list[tuple[str, bool]]:
    """Tokenize text into ``(token, is_stem)`` pairs where ``is_stem=True`` marks stem expansions."""
    return [(tok, kind == "stem") for tok, kind in tokenize_for_bm25_detailed(text)]


def tokenize_for_bm25(text: str) -> list[str]:
    """Tokenize mixed English/financial/regulatory/bilingual-CJK text for BM25."""
    return [tok for tok, _ in tokenize_for_bm25_typed(text)]


def hash_term(term: str) -> int:
    """Deterministic uint32 feature hash (BLAKE2b-32) stable across incremental runs."""
    return int.from_bytes(hashlib.blake2b(term.encode("utf-8"), digest_size=4).digest(), "little")


class BM25SparseEncoder:
    """Stateless feature-hashed BM25F encoder paired with Qdrant ``Modifier.IDF``.

    Tracks incremental corpus length statistics (``doc_token_stats``, ``num_docs``,
    ``avg_doc_len``, ``baseline_avg_doc_len``) while delegating exact global IDF
    multiplication to Qdrant at query time.
    """

    DEFAULT_AVG_DOC_LEN: float = 128.0
    DEFAULT_QUERY_STEM_WEIGHT: float = 0.55
    DEFAULT_QUERY_BIGRAM_WEIGHT: float = 0.65
    DEFAULT_QUERY_SYNONYM_WEIGHT: float = 0.45

    def __init__(
        self,
        k1: float = 1.5,
        b: float = 0.75,
        query_stem_weight: float = DEFAULT_QUERY_STEM_WEIGHT,
        query_bigram_weight: float = DEFAULT_QUERY_BIGRAM_WEIGHT,
        query_synonym_weight: float = DEFAULT_QUERY_SYNONYM_WEIGHT,
        synonym_registry: FinancialSynonymRegistry | None = None,
    ) -> None:
        self.k1 = k1
        self.b = b
        self.query_stem_weight = float(query_stem_weight)
        self.query_bigram_weight = float(query_bigram_weight)
        self.query_synonym_weight = float(query_synonym_weight)
        self.synonym_registry = synonym_registry
        self.doc_token_stats: dict[str, tuple[int, int]] = {}
        self.num_docs: int = 0
        self.avg_doc_len: float = self.DEFAULT_AVG_DOC_LEN
        self.baseline_avg_doc_len: float | None = None

    def sync_hyperparams(
        self,
        k1: float,
        b: float,
        query_stem_weight: float | None = None,
        query_bigram_weight: float | None = None,
        query_synonym_weight: float | None = None,
        synonym_registry: FinancialSynonymRegistry | None = None,
    ) -> None:
        """Apply updated ``k1`` / ``b`` / query weighting hyperparameters from config."""
        self.k1 = float(k1)
        self.b = float(b)
        if query_stem_weight is not None:
            self.query_stem_weight = float(query_stem_weight)
        if query_bigram_weight is not None:
            self.query_bigram_weight = float(query_bigram_weight)
        if query_synonym_weight is not None:
            self.query_synonym_weight = float(query_synonym_weight)
        if synonym_registry is not None:
            self.synonym_registry = synonym_registry

    def clone(self) -> BM25SparseEncoder:
        """Return an isolated copy so staged/incremental rebuilds never mutate live state on error."""
        copy = BM25SparseEncoder(
            k1=self.k1,
            b=self.b,
            query_stem_weight=self.query_stem_weight,
            query_bigram_weight=self.query_bigram_weight,
            query_synonym_weight=self.query_synonym_weight,
            synonym_registry=self.synonym_registry,
        )
        copy.doc_token_stats = dict(self.doc_token_stats)
        copy.num_docs = self.num_docs
        copy.avg_doc_len = self.avg_doc_len
        copy.baseline_avg_doc_len = self.baseline_avg_doc_len
        return copy

    def _recompute_aggregates(self) -> None:
        total_chunks = sum(count for count, _ in self.doc_token_stats.values())
        total_tokens = sum(toks for _, toks in self.doc_token_stats.values())
        self.num_docs = total_chunks
        self.avg_doc_len = (
            (total_tokens / total_chunks) if total_chunks > 0 else self.DEFAULT_AVG_DOC_LEN
        )
        if self.baseline_avg_doc_len is None and total_chunks > 0:
            self.baseline_avg_doc_len = self.avg_doc_len

    def record_baseline(self) -> None:
        """Anchor ``baseline_avg_doc_len`` after a full reset/rebuild for drift tracking."""
        self.baseline_avg_doc_len = self.avg_doc_len if self.num_docs > 0 else None

    def avg_doc_len_drift_ratio(self) -> float:
        """Relative drift of ``avg_doc_len`` since the last full baseline build."""
        if self.baseline_avg_doc_len is None or self.baseline_avg_doc_len <= 1e-6:
            return 0.0
        return abs(self.avg_doc_len - self.baseline_avg_doc_len) / self.baseline_avg_doc_len

    def fit(self, corpus_texts: list[str]) -> BM25SparseEncoder:
        """Compute aggregate chunk length statistics directly from a flat list of chunk texts."""
        self.doc_token_stats = {}
        self.num_docs = len(corpus_texts)
        total_len = sum(len(tokenize_for_bm25(text)) for text in corpus_texts)
        self.avg_doc_len = (
            (total_len / self.num_docs) if self.num_docs > 0 else self.DEFAULT_AVG_DOC_LEN
        )
        self.record_baseline()
        return self

    def update_doc_stats(self, doc_id: str, chunk_texts: list[str]) -> None:
        """Incrementally record or replace token length stats for a single document."""
        chunk_count = len(chunk_texts)
        if chunk_count == 0:
            self.doc_token_stats.pop(doc_id, None)
        else:
            total_tokens = sum(
                len(tokenize_for_bm25(strip_citation_prefix(t))) for t in chunk_texts
            )
            self.doc_token_stats[doc_id] = (chunk_count, total_tokens)
        self._recompute_aggregates()

    def remove_doc_stats(self, doc_id: str) -> None:
        """Remove a deleted/pruned document from incremental length statistics."""
        if doc_id in self.doc_token_stats:
            del self.doc_token_stats[doc_id]
            self._recompute_aggregates()

    def encode_document(
        self,
        text: str,
        title_boost_text: str | None = None,
        title_boost: float = 1.5,
        context_boost_text: str | None = None,
        context_boost: float = 0.7,
    ) -> dict[int, float]:
        """Compute saturated BM25F TF + length-normalized document weights (no client-side IDF).

        Combines body TF, ``title_boost_text``, and ``context_boost_text`` into pseudo-TF
        *before* ``k1`` saturation so all field weights remain strictly bounded ``< k1 + 1``
        and leading ``[Title | ...]`` prefixes never inflate body ``dl``.
        """
        body_text = (
            strip_citation_prefix(text) if (title_boost_text and title_boost > 0.0) else text
        )
        tokens = tokenize_for_bm25(body_text)
        pseudo_tf: dict[int, float] = {}

        if tokens:
            dl = len(tokens)
            tf_counts = Counter(tokens)
            b_norm = max(1e-6, 1.0 - self.b + self.b * (dl / max(1e-6, self.avg_doc_len)))
            for term, tf in tf_counts.items():
                idx = hash_term(term)
                pseudo_tf[idx] = pseudo_tf.get(idx, 0.0) + (tf / b_norm)

        if title_boost_text and title_boost > 0.0:
            title_hashes = {hash_term(term) for term in tokenize_for_bm25(title_boost_text)}
            for idx in title_hashes:
                pseudo_tf[idx] = pseudo_tf.get(idx, 0.0) + title_boost

        if context_boost_text and context_boost > 0.0:
            ctx_hashes = {hash_term(term) for term in tokenize_for_bm25(context_boost_text)}
            for idx in ctx_hashes:
                pseudo_tf[idx] = pseudo_tf.get(idx, 0.0) + context_boost

        vec: dict[int, float] = {}
        for idx, p_tf in pseudo_tf.items():
            if p_tf <= 0.0:
                continue
            weight = (p_tf * (self.k1 + 1.0)) / (self.k1 + p_tf)
            if weight > 0.0:
                vec[idx] = round(weight, 5)
        return vec

    def encode_query(
        self,
        query: str,
        stem_weight: float | None = None,
        bigram_weight: float | None = None,
        synonym_weight: float | None = None,
    ) -> dict[int, float]:
        """Compute asymmetric query term weights (IDF applied by Qdrant Modifier.IDF)."""
        effective_stem_weight = (
            self.query_stem_weight if stem_weight is None else float(stem_weight)
        )
        effective_bigram_weight = (
            self.query_bigram_weight if bigram_weight is None else float(bigram_weight)
        )
        effective_syn_weight = (
            self.query_synonym_weight if synonym_weight is None else float(synonym_weight)
        )
        detailed_tokens = tokenize_for_bm25_detailed(query)
        if not detailed_tokens:
            return {}

        surface_tf: Counter[str] = Counter()
        stem_tf: Counter[str] = Counter()
        bigram_tf: Counter[str] = Counter()
        for term, kind in detailed_tokens:
            if kind == "stem":
                stem_tf[term] += 1
            elif kind == "bigram":
                bigram_tf[term] += 1
            else:
                surface_tf[term] += 1

        vec: dict[int, float] = {}
        for term, tf in surface_tf.items():
            idx = hash_term(term)
            weight = 1.0 + math.log(tf)
            if weight > 0.0:
                vec[idx] = vec.get(idx, 0.0) + weight

        if effective_stem_weight > 0.0:
            for term, tf in stem_tf.items():
                if term in surface_tf:
                    continue
                idx = hash_term(term)
                weight = effective_stem_weight * (1.0 + math.log(tf))
                if weight > 0.0:
                    vec[idx] = vec.get(idx, 0.0) + weight

        if effective_bigram_weight > 0.0:
            for term, tf in bigram_tf.items():
                if term in surface_tf:
                    continue
                idx = hash_term(term)
                weight = effective_bigram_weight * (1.0 + math.log(tf))
                if weight > 0.0:
                    vec[idx] = vec.get(idx, 0.0) + weight

        # Query-side financial acronym/synonym expansion (elementwise max, never overrides surface)
        if self.synonym_registry is not None and effective_syn_weight > 0.0:
            syn_phrases = self.synonym_registry.expand_phrases(query)
            if syn_phrases:
                syn_terms = {
                    tok
                    for phrase in syn_phrases
                    for tok, kind in tokenize_for_bm25_detailed(phrase)
                    if kind != "stem"
                }
                for term in syn_terms:
                    idx = hash_term(term)
                    prev = vec.get(idx)
                    if prev is None or effective_syn_weight > prev:
                        vec[idx] = effective_syn_weight

        return {idx: round(w, 5) for idx, w in vec.items() if w > 0.0}

    def encode_query_texts(
        self,
        queries: list[str],
        stem_weight: float | None = None,
    ) -> dict[int, float]:
        """Merge multiple query strings via elementwise max without double-counting shared terms."""
        merged: dict[int, float] = {}
        seen: set[str] = set()
        for q in queries:
            cleaned = q.strip()
            if not cleaned:
                continue
            key = cleaned.lower()
            if key in seen:
                continue
            seen.add(key)
            q_vec = self.encode_query(cleaned, stem_weight=stem_weight)
            for idx, weight in q_vec.items():
                prev = merged.get(idx)
                if prev is None or weight > prev:
                    merged[idx] = weight
        return merged

    def to_dict(self) -> dict[str, Any]:
        """Serialize v2 BM25 hyperparameters, baseline & incremental length statistics."""
        return {
            "version": 2,
            "k1": self.k1,
            "b": self.b,
            "query_stem_weight": self.query_stem_weight,
            "query_bigram_weight": self.query_bigram_weight,
            "query_synonym_weight": self.query_synonym_weight,
            "num_docs": self.num_docs,
            "avg_doc_len": self.avg_doc_len,
            "baseline_avg_doc_len": self.baseline_avg_doc_len,
            "doc_token_stats": {
                doc_id: [count, total_tokens]
                for doc_id, (count, total_tokens) in sorted(self.doc_token_stats.items())
            },
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any], source: str = "<dict>") -> BM25SparseEncoder:
        """Deserialize v2 BM25 length statistics from a dict (fails loudly on legacy v1)."""
        version = int(raw.get("version", 1))
        if version < 2:
            raise RuntimeError(
                f"Legacy BM25 stats schema (version={version}) detected at '{source}'. "
                "Delete this file or re-run ingestion with --reset to rebuild using "
                "stateless v2 BM25 stats."
            )
        enc = cls(
            k1=float(raw["k1"]),
            b=float(raw["b"]),
            query_stem_weight=float(raw.get("query_stem_weight", cls.DEFAULT_QUERY_STEM_WEIGHT)),
            query_bigram_weight=float(
                raw.get("query_bigram_weight", cls.DEFAULT_QUERY_BIGRAM_WEIGHT)
            ),
            query_synonym_weight=float(
                raw.get("query_synonym_weight", cls.DEFAULT_QUERY_SYNONYM_WEIGHT)
            ),
        )
        enc.num_docs = int(raw.get("num_docs", 0))
        enc.avg_doc_len = float(raw.get("avg_doc_len", cls.DEFAULT_AVG_DOC_LEN))
        raw_baseline = raw.get("baseline_avg_doc_len")
        enc.baseline_avg_doc_len = (
            float(raw_baseline)
            if raw_baseline is not None
            else (enc.avg_doc_len if enc.num_docs > 0 else None)
        )
        raw_stats = raw.get("doc_token_stats", {})
        if isinstance(raw_stats, dict):
            enc.doc_token_stats = {
                str(doc_id): (int(pair[0]), int(pair[1]))
                for doc_id, pair in raw_stats.items()
                if isinstance(pair, (list, tuple)) and len(pair) == 2
            }
        return enc

    def save(self, path: str | Path) -> None:
        """Atomically persist BM25 hyperparameters and incremental length statistics."""
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        tmp.replace(out)

    @classmethod
    def load(cls, path: str | Path) -> BM25SparseEncoder:
        """Load persisted v2 BM25 length statistics from JSON (fails loudly on legacy v1)."""
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(raw, source=str(path))
