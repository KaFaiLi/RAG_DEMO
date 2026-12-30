"""LangChain-powered query optimization: Rewriting, HyDE & Selective Multi-Query Expansion."""

from __future__ import annotations

import logging
import re
from typing import TYPE_CHECKING

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field

from src.config import QueryOptimizerConfig

if TYPE_CHECKING:
    from src.retrieval.query_analyzer import QueryProfile

logger = logging.getLogger(__name__)


def normalize_query_key(query: str) -> str:
    """Normalize whitespace and casing for query equivalence & deduplication checks."""
    return re.sub(r"\s+", " ", query.strip()).lower()


def queries_equivalent(first: str, second: str) -> bool:
    """Return True when two query strings differ only by outer/inner whitespace or casing."""
    return normalize_query_key(first) == normalize_query_key(second)


def _dedupe_queries(anchor: str, extras: list[str], max_total: int) -> list[str]:
    """Build an order-preserving deduplicated query list anchored on ``anchor``."""
    anchor_clean = anchor.strip()
    deduped = [anchor_clean] if anchor_clean else []
    seen = {normalize_query_key(anchor_clean)} if anchor_clean else set()
    for q in extras:
        q_clean = q.strip().strip('"').strip("'")
        key = normalize_query_key(q_clean)
        if q_clean and key not in seen:
            deduped.append(q_clean)
            seen.add(key)
        if len(deduped) >= max_total:
            break
    return deduped


class _MultiQueryOutput(BaseModel):
    queries: list[str] = Field(description="2 to 4 distinct search sub-queries")


class _CombinedQueryOptimizationOutput(BaseModel):
    rewritten_query: str = Field(
        description=(
            "Rewritten self-contained financial search query preserving exact tickers, "
            "company names, filing/regulatory codes, and financial metrics"
        )
    )
    sub_queries: list[str] = Field(
        default_factory=list,
        description="Distinct complementary search sub-queries covering different aspects or document types",
    )
    hyde_passage: str | None = Field(
        default=None,
        description="Concise 80-120 word hypothetical financial passage (only when requested, else null)",
    )


class QueryOptimizer:
    """Toggleable sync & async query-side enhancer backed by LangChain chat models."""

    def __init__(
        self,
        config: QueryOptimizerConfig,
        llm: BaseChatModel | None = None,
        is_mock: bool = False,
    ) -> None:
        self.config = config
        self.llm = llm
        self.is_mock = is_mock

    def _should_expand_multi_query(self, query_profile: QueryProfile | None = None) -> bool:
        mode = self.config.multi_query_mode
        if mode == "always":
            return True
        if mode == "selective":
            return query_profile is not None and query_profile.is_multi_hop_like
        return False

    def _rewrite_prompt(self) -> ChatPromptTemplate:
        return ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    "You rewrite user questions for enterprise financial document retrieval. "
                    f"Today's reference date is {self.config.reference_date}. "
                    "Resolve relative date phrases (e.g., 'last quarter', '上季度', 'latest FY') "
                    "into explicit dates/fiscal periods when possible using context. "
                    "Keep tickers, company names, filing/regulatory codes, and exact financial "
                    "metrics intact. Return ONLY the rewritten search query string with no explanation.",
                ),
                (
                    "human",
                    "Conversation context:\n{history}\n\nOriginal query: {query}",
                ),
            ]
        )

    def _hyde_prompt(self) -> ChatPromptTemplate:
        return ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    "Write a concise, factual-sounding 1-paragraph excerpt (80-120 words) from "
                    "an annual report, earnings deck, or financial filing that would directly "
                    "answer the user's question. Do not add disclaimers.",
                ),
                ("human", "{query}"),
            ]
        )

    def _multi_query_prompt(self) -> ChatPromptTemplate:
        return ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    f"Decompose the financial question into {self.config.multi_query_count} "
                    "distinct, concise search queries covering different aspects, synonyms, "
                    "or target documents (e.g., income statement table, slides, transcript, email).",
                ),
                ("human", "{query}"),
            ]
        )

    def _combined_prompt(self, *, use_multi_query: bool) -> ChatPromptTemplate:
        instructions: list[str] = [
            "You optimize user questions for enterprise financial document retrieval.",
            f"Today's reference date is {self.config.reference_date}.",
        ]
        if self.config.enable_rewriting:
            instructions.append(
                "1. rewritten_query: Resolve relative date phrases (e.g., 'last quarter', "
                "'上季度', 'latest FY') and conversation pronouns into explicit dates, fiscal "
                "periods, and entities. Keep tickers, company names, filing/regulatory codes, "
                "and exact financial metrics intact."
            )
        else:
            instructions.append(
                "1. rewritten_query: Return the original query verbatim without modification."
            )

        if use_multi_query:
            instructions.append(
                f"2. sub_queries: Decompose the query into {self.config.multi_query_count} "
                "distinct, concise search sub-queries covering complementary aspects, synonyms, "
                "or target documents (tables, slides, filings, memos)."
            )
        else:
            instructions.append("2. sub_queries: Return an empty list [].")

        if self.config.enable_hyde:
            instructions.append(
                "3. hyde_passage: Write a concise, factual-sounding 80-120 word excerpt from "
                "an annual report, earnings deck, or filing that directly answers the question."
            )
        else:
            instructions.append("3. hyde_passage: Return null.")

        return ChatPromptTemplate.from_messages(
            [
                ("system", "\n".join(instructions)),
                ("human", "Conversation context:\n{history}\n\nOriginal query: {query}"),
            ]
        )

    def _parse_combined_output(
        self,
        query: str,
        out: object,
        *,
        use_multi_query: bool,
    ) -> tuple[str, list[str], str | None]:
        if isinstance(out, _CombinedQueryOptimizationOutput):
            cleaned_rewritten = out.rewritten_query.strip().strip('"').strip("'")
            rewritten = (cleaned_rewritten or query) if self.config.enable_rewriting else query
            sub_queries = (
                _dedupe_queries(
                    rewritten,
                    out.sub_queries,
                    max_total=self.config.multi_query_count + 1,
                )
                if use_multi_query
                else [rewritten]
            )
            hyde_doc = (
                (out.hyde_passage.strip() or None)
                if (self.config.enable_hyde and out.hyde_passage)
                else None
            )
            return rewritten, sub_queries, hyde_doc
        return query, [query], None

    def rewrite_query(self, query: str, chat_history: str = "") -> str:
        """Resolve relative time expressions and sharpen financial terminology."""
        if not self.config.enable_rewriting or self.llm is None or self.is_mock:
            return query
        try:
            resp = (self._rewrite_prompt() | self.llm).invoke(
                {"history": chat_history or "(none)", "query": query}
            )
            text = resp.content if isinstance(resp.content, str) else str(resp.content)
            return text.strip().strip('"').strip("'") or query
        except Exception as exc:
            logger.warning("Query rewriting failed; using original query: %s", exc)
            return query

    async def arewrite_query(self, query: str, chat_history: str = "") -> str:
        if not self.config.enable_rewriting or self.llm is None or self.is_mock:
            return query
        try:
            resp = await (self._rewrite_prompt() | self.llm).ainvoke(
                {"history": chat_history or "(none)", "query": query}
            )
            text = resp.content if isinstance(resp.content, str) else str(resp.content)
            return text.strip().strip('"').strip("'") or query
        except Exception as exc:
            logger.warning("Async query rewriting failed; using original query: %s", exc)
            return query

    def generate_hyde(self, query: str) -> str | None:
        """Generate a hypothetical financial document passage for dense embedding search."""
        if not self.config.enable_hyde or self.llm is None or self.is_mock:
            return None
        try:
            resp = (self._hyde_prompt() | self.llm).invoke({"query": query})
            text = resp.content if isinstance(resp.content, str) else str(resp.content)
            return text.strip() or None
        except Exception as exc:
            logger.warning("HyDE generation failed: %s", exc)
            return None

    async def agenerate_hyde(self, query: str) -> str | None:
        if not self.config.enable_hyde or self.llm is None or self.is_mock:
            return None
        try:
            resp = await (self._hyde_prompt() | self.llm).ainvoke({"query": query})
            text = resp.content if isinstance(resp.content, str) else str(resp.content)
            return text.strip() or None
        except Exception as exc:
            logger.warning("Async HyDE generation failed: %s", exc)
            return None

    def expand_multi_query(
        self,
        query: str,
        *,
        query_profile: QueryProfile | None = None,
    ) -> list[str]:
        """Decompose complex multi-hop questions into 2–4 complementary sub-queries."""
        if not self._should_expand_multi_query(query_profile) or self.llm is None or self.is_mock:
            return [query]
        try:
            structured = self.llm.with_structured_output(_MultiQueryOutput)
            out = (self._multi_query_prompt() | structured).invoke({"query": query})
            if isinstance(out, _MultiQueryOutput) and out.queries:
                return _dedupe_queries(
                    query,
                    out.queries,
                    max_total=self.config.multi_query_count + 1,
                )
        except Exception as exc:
            logger.warning("Multi-query expansion failed; using base query: %s", exc)
        return [query]

    async def aexpand_multi_query(
        self,
        query: str,
        *,
        query_profile: QueryProfile | None = None,
    ) -> list[str]:
        if not self._should_expand_multi_query(query_profile) or self.llm is None or self.is_mock:
            return [query]
        try:
            structured = self.llm.with_structured_output(_MultiQueryOutput)
            out = await (self._multi_query_prompt() | structured).ainvoke({"query": query})
            if isinstance(out, _MultiQueryOutput) and out.queries:
                return _dedupe_queries(
                    query,
                    out.queries,
                    max_total=self.config.multi_query_count + 1,
                )
        except Exception as exc:
            logger.warning("Async multi-query expansion failed; using base query: %s", exc)
        return [query]

    def _optimize_combined(
        self,
        query: str,
        chat_history: str = "",
        *,
        use_multi_query: bool = False,
    ) -> tuple[str, list[str], str | None]:
        assert self.llm is not None
        try:
            structured = self.llm.with_structured_output(_CombinedQueryOptimizationOutput)
            out = (self._combined_prompt(use_multi_query=use_multi_query) | structured).invoke(
                {"history": chat_history or "(none)", "query": query}
            )
            return self._parse_combined_output(query, out, use_multi_query=use_multi_query)
        except Exception as exc:
            logger.warning(
                "Combined query optimization failed; falling back to original query: %s", exc
            )
        return query, [query], None

    async def _aoptimize_combined(
        self,
        query: str,
        chat_history: str = "",
        *,
        use_multi_query: bool = False,
    ) -> tuple[str, list[str], str | None]:
        assert self.llm is not None
        try:
            structured = self.llm.with_structured_output(_CombinedQueryOptimizationOutput)
            out = await (
                self._combined_prompt(use_multi_query=use_multi_query) | structured
            ).ainvoke({"history": chat_history or "(none)", "query": query})
            return self._parse_combined_output(query, out, use_multi_query=use_multi_query)
        except Exception as exc:
            logger.warning(
                "Async combined query optimization failed; falling back to original query: %s", exc
            )
        return query, [query], None

    def optimize(
        self,
        query: str,
        chat_history: str = "",
        *,
        query_profile: QueryProfile | None = None,
    ) -> tuple[str, list[str], str | None]:
        """Return ``(rewritten_query, search_queries, hyde_document)`` synchronously."""
        if self.llm is None or self.is_mock:
            return query, [query], None

        use_multi = self._should_expand_multi_query(query_profile)
        active_stages = (
            int(self.config.enable_rewriting) + int(use_multi) + int(self.config.enable_hyde)
        )
        if active_stages == 0:
            return query, [query], None
        if active_stages >= 2:
            return self._optimize_combined(
                query, chat_history=chat_history, use_multi_query=use_multi
            )
        if self.config.enable_rewriting:
            rewritten = self.rewrite_query(query, chat_history=chat_history)
            return rewritten, [rewritten], None
        if use_multi:
            return query, self.expand_multi_query(query, query_profile=query_profile), None
        return query, [query], self.generate_hyde(query)

    async def aoptimize(
        self,
        query: str,
        chat_history: str = "",
        *,
        query_profile: QueryProfile | None = None,
    ) -> tuple[str, list[str], str | None]:
        """Return ``(rewritten_query, search_queries, hyde_document)`` asynchronously."""
        if self.llm is None or self.is_mock:
            return query, [query], None

        use_multi = self._should_expand_multi_query(query_profile)
        active_stages = (
            int(self.config.enable_rewriting) + int(use_multi) + int(self.config.enable_hyde)
        )
        if active_stages == 0:
            return query, [query], None
        if active_stages >= 2:
            return await self._aoptimize_combined(
                query, chat_history=chat_history, use_multi_query=use_multi
            )
        if self.config.enable_rewriting:
            rewritten = await self.arewrite_query(query, chat_history=chat_history)
            return rewritten, [rewritten], None
        if use_multi:
            return query, await self.aexpand_multi_query(query, query_profile=query_profile), None
        return query, [query], await self.agenerate_hyde(query)
