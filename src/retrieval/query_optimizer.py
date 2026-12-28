"""LangChain-powered query optimization: Rewriting, HyDE, and Multi-Query Expansion."""

from __future__ import annotations

import logging

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field

from src.config import QueryOptimizerConfig

logger = logging.getLogger(__name__)


class _MultiQueryOutput(BaseModel):
    queries: list[str] = Field(description="2 to 4 distinct search sub-queries")


class QueryOptimizer:
    """Toggleable query-side enhancer backed by LangChain chat models."""

    def __init__(
        self,
        config: QueryOptimizerConfig,
        llm: BaseChatModel | None = None,
        is_mock: bool = False,
    ) -> None:
        self.config = config
        self.llm = llm
        self.is_mock = is_mock

    def rewrite_query(self, query: str, chat_history: str = "") -> str:
        """Resolve relative time expressions and sharpen financial terminology."""
        if not self.config.enable_rewriting or self.llm is None or self.is_mock:
            return query

        prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    "You rewrite user questions for enterprise financial document retrieval. "
                    f"Today's reference date is {self.config.reference_date}. "
                    "Resolve relative date phrases (e.g., 'last quarter', '上季度', 'latest FY') "
                    "into explicit dates/fiscal periods when possible using context. "
                    "Keep tickers, company names, and exact financial metrics intact. "
                    "Return ONLY the rewritten search query string with no explanation.",
                ),
                (
                    "human",
                    "Conversation context:\n{history}\n\nOriginal query: {query}",
                ),
            ]
        )
        try:
            chain = prompt | self.llm
            resp = chain.invoke({"history": chat_history or "(none)", "query": query})
            text = resp.content if isinstance(resp.content, str) else str(resp.content)
            cleaned = text.strip().strip('"').strip("'")
            return cleaned or query
        except Exception as exc:
            logger.warning("Query rewriting failed; using original query: %s", exc)
            return query

    def generate_hyde(self, query: str) -> str | None:
        """Generate a hypothetical financial document passage for dense embedding search."""
        if not self.config.enable_hyde or self.llm is None or self.is_mock:
            return None

        prompt = ChatPromptTemplate.from_messages(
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
        try:
            chain = prompt | self.llm
            resp = chain.invoke({"query": query})
            text = resp.content if isinstance(resp.content, str) else str(resp.content)
            return text.strip() or None
        except Exception as exc:
            logger.warning("HyDE generation failed: %s", exc)
            return None

    def expand_multi_query(self, query: str) -> list[str]:
        """Decompose complex multi-hop questions into 2–4 complementary sub-queries."""
        if not self.config.enable_multi_query or self.llm is None or self.is_mock:
            return [query]

        prompt = ChatPromptTemplate.from_messages(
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
        try:
            structured = self.llm.with_structured_output(_MultiQueryOutput)
            out = (prompt | structured).invoke({"query": query})
            if isinstance(out, _MultiQueryOutput) and out.queries:
                deduped = [query]
                for q in out.queries:
                    q_clean = q.strip()
                    if q_clean and q_clean not in deduped:
                        deduped.append(q_clean)
                return deduped[: self.config.multi_query_count + 1]
        except Exception as exc:
            logger.warning("Multi-query expansion failed; using base query: %s", exc)
        return [query]

    def optimize(self, query: str, chat_history: str = "") -> tuple[str, list[str], str | None]:
        """Return ``(rewritten_query, search_queries, hyde_document)``."""
        rewritten = self.rewrite_query(query, chat_history=chat_history)
        sub_queries = self.expand_multi_query(rewritten)
        hyde_doc = self.generate_hyde(rewritten)
        return rewritten, sub_queries, hyde_doc
