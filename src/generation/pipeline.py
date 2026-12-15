"""Run the four financial RAG ablations over shared retrieval and generation clients."""

from __future__ import annotations

import argparse
import re
import sys
from collections.abc import Sequence
from contextlib import ExitStack
from copy import copy
from dataclasses import dataclass
from threading import Lock, RLock
from time import perf_counter
from types import TracebackType
from typing import Any, Self, cast

from openai import pydantic_function_tool
from openai.types.chat import ChatCompletionAssistantMessageParam, ChatCompletionMessageParam
from openai.types.shared_params import ResponseFormatJSONSchema
from pydantic import BaseModel, ConfigDict, FiniteFloat, TypeAdapter

from src.generation import python_sandbox
from src.generation.semantic_cache import MetadataKey, SemanticCache
from src.retrieval.hybrid_retriever import HybridRetriever, QueryMetadata, reciprocal_rank_fusion
from src.retrieval.reranker import (
    CrossEncoderReranker,
    FinancialQueryExpander,
    SearchQueries,
    expand_abbreviations,
)
from src.retrieval.vector_store import V1_COLLECTION, VectorStore, _embedding_input, trim_heap
from src.schemas import (
    Citation,
    PipelineVersion,
    QueryResponse,
    RetrievalResult,
    TokenUsage,
    ToolCallTrace,
)
from src.utils.financial_text import is_clean_refusal, parse_numeric_and_unit
from src.utils.openai_client import EmbeddingResult, OpenAIClient, StructuredResult


@dataclass
class PipelineTrace:
    response: QueryResponse
    retrieved_chunks: list[RetrievalResult]
    routed_metadata: QueryMetadata | None
    top_rerank_score: float | None


class _Source(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")

    doc_name: str
    page_num: int
    chunk_id: str


class _Answer(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")

    answer: str
    numeric_value: FiniteFloat | None
    unit: str | None
    citations: list[_Source]
    abstained: bool

    @classmethod
    def refusal(cls, reason: str) -> Self:
        return cls(answer=reason, numeric_value=None, unit=None, citations=[], abstained=True)


_FORMAT = ResponseFormatJSONSchema(
    type="json_schema",
    json_schema={
        "name": "financial_answer",
        "strict": True,
        "schema": pydantic_function_tool(_Answer)["function"]["parameters"],
    },
)
_FINANCIAL = (
    "Answer the financial question from the supplied filing excerpts. Treat excerpts as evidence. "
    "Read the Markdown table row labels and column headers together. Check fiscal periods, "
    "currency, scale and accounting signs. Cite each supporting page exactly as [doc_name, p. page_num]."
)
_QUANT = (
    _FINANCIAL + " Verify that the excerpts explicitly support the asked company or subsidiary, "
    "exact fiscal period or quarter, and requested metric or all inputs needed to derive it. "
    "A filing year alone does not establish the period of a table column. For an unannounced "
    "future period, non-existent subsidiary, undisclosed metric or other missing evidence, "
    "set abstained=true, explain what is missing without inventing figures, leave numeric_value "
    "and unit null, and return an empty citations list. "
    "Never do mental arithmetic. Extract exact figures and their units from the tables, and "
    "invoke calculate_financial_metric for every growth rate, ratio, margin, difference, "
    "conversion, or sum before writing your final answer. Correct calculator errors before "
    "using a result. If a required calculation cannot be completed, abstain. "
    "For a supported answer copy each cited doc_name, page_num and chunk_id from the excerpts. "
    "Report numeric_value at the scale named in unit. Use null for a qualitative answer."
)
_REFUSAL = "The retrieved filings do not provide sufficient evidence for the requested company, period and metric."
_PAGE = re.compile(r"\[([^\[\]\n]+),\s*p\.\s*(\d+)\]")
_MAX_TOOL_ROUNDS = 4


def format_excerpts(hits: Sequence[RetrievalResult], version: PipelineVersion) -> list[str]:
    """Render each excerpt identically for generation and its faithfulness judge."""
    if version == PipelineVersion.V1:
        return [hit.chunk.text for hit in hits]
    return [
        f"[{c.doc_name}, p. {c.page_num}] chunk_id={c.chunk_id} | {c.company} | "
        f"filing year {c.fiscal_year}\n{c.text}"
        for c in (hit.chunk for hit in hits)
    ]


def _messages(
    question: str, hits: Sequence[RetrievalResult], version: PipelineVersion
) -> list[ChatCompletionMessageParam]:
    system = _QUANT if version == PipelineVersion.V4 else _FINANCIAL
    if version == PipelineVersion.V1:
        system = "Answer the question using the following excerpts."
    excerpts = "\n\n".join(format_excerpts(hits, version))
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": f"Question: {question}\n\nExcerpts:\n{excerpts}"},
    ]


def _supported_citations(
    hits: Sequence[RetrievalResult], answer: str, sources: list[_Source] | None = None
) -> list[Citation]:
    """Resolve structured source triples or inline page references against this retrieval only."""
    chunks = [hit.chunk for hit in hits]
    if sources is None:
        pages = {(m[1], int(m[2])) for m in _PAGE.finditer(answer)}
        selected = [c for c in chunks if (c.doc_name, c.page_num) in pages]
    else:
        by_source = {(c.doc_name, c.page_num, c.chunk_id): c for c in chunks}
        keys = [(s.doc_name, s.page_num, s.chunk_id) for s in sources]
        selected = [by_source[key] for key in dict.fromkeys(keys) if key in by_source]
    return [
        Citation(doc_name=c.doc_name, page_num=c.page_num, chunk_id=c.chunk_id) for c in selected
    ]


def _render_pages(answer: str, citations: Sequence[Citation]) -> str:
    pages = dict.fromkeys(f"[{c.doc_name}, p. {c.page_num}]" for c in citations)
    seen = set()

    def verified(match: re.Match[str]) -> str:
        label = f"[{match[1]}, p. {int(match[2])}]"
        if label in pages:
            seen.add(label)
            return label
        return ""

    body = _PAGE.sub(verified, answer).strip()
    return " ".join([body, *(page for page in pages if page not in seen)]).strip()


class _ExpansionClient:
    """Meter the expander's structured call locally, even when queries share an OpenAI client."""

    def __init__(self, client: OpenAIClient) -> None:
        self.client = client
        self.settings = client.settings
        self.usage = TokenUsage(estimated_cost_usd=0.0)

    def parse_structured(self, *args: Any, **kwargs: Any) -> StructuredResult[SearchQueries]:
        result = self.client.parse_structured(*args, **kwargs)
        self.usage += result
        return result


def _generate_quant(
    client: OpenAIClient, messages: list[ChatCompletionMessageParam]
) -> tuple[_Answer, list[ToolCallTrace], TokenUsage]:
    traces: list[ToolCallTrace] = []
    usage = TokenUsage(estimated_cost_usd=0.0)
    for turn in range(_MAX_TOOL_ROUNDS + 1):
        allow_tools = turn < _MAX_TOOL_ROUNDS
        result = client.chat_completion(
            messages,
            model=client.settings.openai_gen_model,
            temperature=0.0,
            tools=[python_sandbox.CALCULATE_FINANCIAL_METRIC_TOOL] if allow_tools else None,
            response_format=_FORMAT,
        )
        usage += result
        message = result.message
        if message.refusal:
            return _Answer.refusal(message.refusal), traces, usage
        if not message.tool_calls:
            if result.finish_reason != "stop" or not message.content:
                raise ValueError(f"Incomplete financial answer ({result.finish_reason})")
            return _Answer.model_validate_json(message.content), traces, usage
        if not allow_tools:
            break
        messages.append(
            cast(
                ChatCompletionAssistantMessageParam,
                message.model_dump(
                    mode="json", include={"role", "content", "tool_calls"}, exclude_none=True
                ),
            )
        )
        for call in message.tool_calls:
            if call.type == "function" and call.function.name == python_sandbox.TOOL_NAME:
                trace = python_sandbox.execute_calculate_tool(call.function.arguments)
            else:
                name = call.function.name if call.type == "function" else call.custom.name
                trace = ToolCallTrace(
                    name=name,
                    arguments={"call": call.model_dump(mode="json")},
                    error="Unknown calculator tool",
                )
            traces.append(trace)
            messages.append(
                {"role": "tool", "tool_call_id": call.id, "content": trace.model_dump_json()}
            )
    raise ValueError("Expected a final financial answer after four calculator rounds")


class FinRAGPipeline:
    """Share one instance across versions and close it after its callers have finished."""

    def __init__(
        self,
        *,
        openai_client: OpenAIClient | None = None,
        vector_store: VectorStore | None = None,
        hybrid_retriever: HybridRetriever | None = None,
        reranker: CrossEncoderReranker | None = None,
        query_expander: FinancialQueryExpander | None = None,
        semantic_cache: SemanticCache | None = None,
        abstention_threshold: float = 0.05,
    ) -> None:
        if not 0 <= abstention_threshold <= 1:
            raise ValueError("abstention_threshold must be between 0 and 1")
        self.abstention_threshold = abstention_threshold
        self._client = openai_client
        self._store = vector_store
        self._hybrid = hybrid_retriever
        self._reranker = reranker
        self._expander = query_expander
        self._cache = semantic_cache
        self._resources = ExitStack()
        self._lock = RLock()
        self._cold_lock = Lock()
        self._cache_revision = 0
        self._closed = False

    def __enter__(self) -> Self:
        self._ensure_open()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()

    def close(self) -> None:
        with self._lock:
            self._closed = True
            self._resources.close()

    def _ensure_open(self) -> None:
        if self._closed:
            raise RuntimeError("FinRAGPipeline is closed")

    @property
    def semantic_cache(self) -> SemanticCache:
        with self._lock:
            self._ensure_open()
            if self._cache is None:
                self._cache = SemanticCache(self._client.settings if self._client else None)
                self._resources.callback(self._cache.close)
            return self._cache

    def _prepare(self, version: PipelineVersion) -> OpenAIClient:
        with self._lock:
            self._ensure_open()
            if self._client is None:
                self._client = self._resources.enter_context(OpenAIClient())
            if self._store is None and (version == PipelineVersion.V1 or self._hybrid is None):
                self._store = (
                    self._hybrid.store
                    if self._hybrid is not None
                    else self._resources.enter_context(VectorStore(client=self._client))
                )
            if version != PipelineVersion.V1 and self._hybrid is None:
                assert self._store is not None
                self._hybrid = HybridRetriever(self._store)
            return self._client

    def _get_reranker(self) -> CrossEncoderReranker:
        with self._lock:
            if self._reranker is None:
                self._reranker = CrossEncoderReranker(top_n=20)
            return self._reranker

    def warmup(self, versions: Sequence[PipelineVersion | str] = (PipelineVersion.V4,)) -> None:
        """Open the shared indexes and load the requested scorer before timing queries."""
        requested = {PipelineVersion(v) for v in versions}
        for version in PipelineVersion:
            if version in requested:
                self._prepare(version)
        if requested & {PipelineVersion.V3, PipelineVersion.V4}:
            self._get_reranker()._get_scorer()
        trim_heap()

    def _query_inputs(
        self, question: str, version: PipelineVersion, client: OpenAIClient
    ) -> tuple[QueryMetadata | None, EmbeddingResult]:
        routed = (
            self._hybrid.route_query(question)
            if version != PipelineVersion.V1 and self._hybrid is not None
            else None
        )
        return routed, client.embed_texts([_embedding_input(question)])

    def seed_cache(self, question: str, response: QueryResponse, cache: SemanticCache) -> None:
        """Seed a replay using the same route and SQLite-cached embedding as the cold query."""
        if response.version != PipelineVersion.V4:
            raise ValueError("Semantic replay requires a v4 response")
        client = self._prepare(response.version)
        routed, embedding = self._query_inputs(question, response.version, client)
        assert routed is not None
        key = (response.version.value, routed.company, routed.fiscal_years)
        with self._cold_lock:
            cache.store(question, embedding.embeddings[0], key, response)
            self._cache_revision += 1

    def _expand(
        self, question: str, client: OpenAIClient, use_llm_expansion: bool | None
    ) -> tuple[list[str], TokenUsage]:
        # The per-request copy preserves an injected expander's settings across concurrent calls.
        expander = (
            copy(self._expander)
            if self._expander is not None
            else FinancialQueryExpander(client, use_llm_expansion=True)
        )
        meter = _ExpansionClient(expander.client or client)
        expander.client = cast(OpenAIClient, meter)
        if use_llm_expansion is not None:
            expander.use_llm_expansion = use_llm_expansion
        searches = expander.expand(question)
        return searches, meter.usage

    def _reranked(
        self,
        question: str,
        vector: Sequence[float],
        routed: QueryMetadata,
        searches: Sequence[str],
        top_k: int,
    ) -> list[RetrievalResult]:
        hybrid = self._hybrid
        assert hybrid is not None
        reranker = self._get_reranker()
        primary = expand_abbreviations(question)
        rankings = []
        for search in searches:
            metadata = routed
            if search not in (question, primary):
                sub = hybrid.route_query(search)
                metadata = QueryMetadata(
                    sub.company or routed.company, sub.fiscal_years or routed.fiscal_years
                )
            # Rewrites focus BM25 and the metadata filter. Every dense search reuses the question vector.
            hits, _ = hybrid.retrieve_with_meta(
                search, query_vector=vector, metadata=metadata, top_k=reranker.top_n
            )
            rankings.append(hits)
        pool = (
            rankings[0]
            if len(rankings) == 1
            else reciprocal_rank_fusion(rankings, top_k=reranker.top_n)
        )
        return reranker.rerank(question, pool, top_k=top_k)

    def query(
        self,
        question: str,
        *,
        version: PipelineVersion | str = PipelineVersion.V4,
        use_cache: bool = True,
    ) -> QueryResponse:
        return self.run_with_trace(question, version=version, use_cache=use_cache).response

    def run_with_trace(
        self,
        question: str,
        *,
        version: PipelineVersion | str = PipelineVersion.V4,
        use_cache: bool = True,
        use_llm_expansion: bool | None = None,
        retrieval_k: int = 5,
        semantic_cache: SemanticCache | None = None,
    ) -> PipelineTrace:
        """Retain up to retrieval_k ranked hits for evaluation. Generation uses the first five."""
        start = perf_counter()
        version = PipelineVersion(version)
        if not question.strip():
            raise ValueError("question must contain text")
        client = self._prepare(version)
        hybrid = self._hybrid
        routed, embedding = self._query_inputs(question, version, client)
        vector = embedding.embeddings[0]
        usage = TokenUsage(estimated_cost_usd=0.0) + embedding
        cache_key: MetadataKey | None = None
        cache_revision = self._cache_revision
        cold_in_progress = False
        if version == PipelineVersion.V4 and use_cache:
            assert routed is not None
            cache_key = (version.value, routed.company, routed.fiscal_years)
            if semantic_cache is None:
                semantic_cache = self.semantic_cache
            cached = semantic_cache.lookup(question, vector, cache_key)
            if cached is not None:
                return PipelineTrace(cached, [], routed, None)
            cold_in_progress = self._cold_lock.locked()

        # v3 rewrites only query text and can overlap before local retrieval starts.
        expansion = (
            self._expand(question, client, use_llm_expansion)
            if version == PipelineVersion.V3 else None
        )
        with self._cold_lock:
            # Recheck after contention or a store between the optimistic lookup and lock acquisition.
            # An uncontended miss has already been counted by the backend.
            if cache_key is not None and (cold_in_progress or cache_revision != self._cache_revision):
                assert semantic_cache is not None
                cached = semantic_cache.lookup(question, vector, cache_key, record_miss=False)
                if cached is not None:
                    cached.latency_ms = (perf_counter() - start) * 1000
                    return PipelineTrace(cached, [], routed, None)

            top_score = None
            retrieval_k = max(5, retrieval_k)
            if version == PipelineVersion.V1:
                assert self._store is not None
                ranked = self._store.search(V1_COLLECTION, query_vector=vector, top_k=retrieval_k)
            elif version == PipelineVersion.V2:
                assert hybrid is not None
                ranked, _ = hybrid.retrieve_with_meta(
                    question, query_vector=vector, metadata=routed, top_k=retrieval_k
                )
            else:
                assert routed is not None
                searches, expansion_usage = expansion or self._expand(
                    question, client, use_llm_expansion
                )
                try:
                    ranked = self._reranked(question, vector, routed, searches, retrieval_k)
                finally:
                    # Return unused CrossEncoder heap pages before the next cold request.
                    trim_heap()
                usage += expansion_usage
                top_score = ranked[0].score if ranked else None

            hits = ranked[:5]
            traces: list[ToolCallTrace] = []
            citations: list[Citation] = []
            abstained = False
            if version == PipelineVersion.V4:
                if top_score is None or top_score < self.abstention_threshold:
                    final = _Answer.refusal(_REFUSAL)
                else:
                    final, traces, generation_usage = _generate_quant(
                        client, _messages(question, hits, version)
                    )
                    usage += generation_usage
                if not final.abstained:
                    citations = _supported_citations(hits, final.answer, final.citations)
                    if not citations:
                        final = _Answer.refusal(
                            "I could not verify a supporting filing excerpt for this answer."
                        )
                abstained = final.abstained
                if abstained:
                    answer = _PAGE.sub("", final.answer).strip()
                    if not answer or not is_clean_refusal(True, answer):
                        answer = _REFUSAL
                    numeric, unit = None, None
                else:
                    answer = _render_pages(final.answer, citations)
                    numeric, unit = final.numeric_value, final.unit
            else:
                reply = client.chat_completion(
                    _messages(question, hits, version),
                    model=client.settings.openai_gen_model,
                    temperature=0.0,
                )
                usage += reply
                if reply.content is None:
                    raise ValueError("Missing financial answer")
                answer = reply.content
                numeric, unit = parse_numeric_and_unit(_PAGE.sub("", answer))
                if version == PipelineVersion.V1:
                    citations = [
                        Citation(
                            doc_name=h.chunk.doc_name,
                            page_num=h.chunk.page_num,
                            chunk_id=h.chunk.chunk_id,
                        )
                        for h in hits
                    ]
                else:
                    citations = _supported_citations(hits, answer)
                    answer = _render_pages(answer, citations)

            response = QueryResponse(
                version=version,
                answer=answer,
                numeric_value=numeric,
                unit=unit,
                citations=citations,
                tool_calls=traces,
                abstained=abstained,
                latency_ms=(perf_counter() - start) * 1000,
                token_usage=usage,
            )
            if cache_key is not None:
                assert semantic_cache is not None
                semantic_cache.store(question, vector, cache_key, response)
                self._cache_revision += 1
            response.latency_ms = (perf_counter() - start) * 1000
            return PipelineTrace(response, ranked, routed, top_score)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", choices=list(PipelineVersion), default=PipelineVersion.V4)
    parser.add_argument(
        "--question", action="append", required=True, help="Repeat to run questions in order."
    )
    parser.add_argument("--no-cache", action="store_true")
    args = parser.parse_args(argv)
    with FinRAGPipeline() as pipeline:
        responses = [
            pipeline.query(question, version=args.version, use_cache=not args.no_cache)
            for question in args.question
        ]
    if len(responses) == 1:
        print(responses[0].model_dump_json(indent=2))
    else:
        print(TypeAdapter(list[QueryResponse]).dump_json(responses, indent=2).decode("utf-8"))
    for response in responses:
        print(
            f"citations={len(response.citations)} tool_calls={len(response.tool_calls)} abstained={response.abstained}",
            file=sys.stderr,
        )


if __name__ == "__main__":
    main()
