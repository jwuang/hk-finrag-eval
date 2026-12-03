"""Table-aware retrieval with financial BM25, metadata routing and reciprocal rank fusion."""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

from rank_bm25 import BM25Okapi

from src.retrieval.vector_store import V2_COLLECTION, VectorStore, load_chunks
from src.schemas import Chunk, RetrievalResult

_TOKEN = re.compile(r"\d{1,5}\.hk\b|\d+(?:,\d{3})+(?:\.\d+)?|\d+\.\d+|[^\W_]+(?:&[^\W_]+)*")
_CONTEXT_PREFIX = re.compile(r"^\[Company:[^\]]*\]\s*")
_STOPWORDS = {
    "a", "according", "an", "and", "annual", "answer", "are", "as", "at", "based", "be",
    "been", "being", "but", "by", "calculate", "can", "company", "could", "determine", "did",
    "do", "does", "during", "fiscal", "following", "for", "from", "given", "had", "has",
    "have", "how", "if", "in", "into", "is", "it", "its", "many", "much", "of", "on", "or",
    "our", "please", "provide", "question", "report", "reported", "reports", "should", "than",
    "that", "the", "their", "them", "there", "these", "they", "this", "those", "to", "using",
    "was", "were", "what", "when", "where", "which", "who", "why", "will", "with", "would",
    "year", "years", "you", "your",
}  # fmt: skip
_YEAR = re.compile(
    r"\bfy[\s'’-]*(\d{4}|\d{2})(?!\w)|(?<![\w.])(\d{4})(?!\w|\.\d|,\d{3}\b|\.hk\b)", re.IGNORECASE
)
_SUFFIX = re.compile(
    r"(?:[ ,]+(?:holdings?|group|limited|ltd|inc|corporation|corp|plc)\.?)+$", re.IGNORECASE
)

# Each group resolves to the spelling actually present in the indexed payloads.
_ALIASES = (
    ("Tencent Holdings", "Tencent", "0700.HK"),
    ("Alibaba Group", "Alibaba", "BABA", "9988.HK"),
    ("Meituan", "3690.HK"),
    ("HSBC Holdings", "HSBC", "0005.HK"),
    ("3M", "MMM"),
    ("Activision Blizzard", "Activision", "ATVI"),
    ("Adobe", "ADBE"),
    ("AES Corporation", "AES"),
    ("Amazon", "Amazon.com", "AMZN"),
    ("Amcor", "AMCR"),
    ("AMD", "Advanced Micro Devices"),
    ("American Express", "Amex", "AXP"),
    ("American Water Works", "AWK"),
    ("Best Buy", "BBY"),
    ("Block", "Block Inc", "XYZ"),
    ("Boeing", "BA"),
    ("Coca-Cola", "Coca Cola", "The Coca-Cola Company", "KO"),
    ("CVS Health", "CVS"),
    ("General Mills", "GIS"),
    ("Johnson & Johnson", "Johnson and Johnson", "J&J", "JNJ"),
    (
        "JPMorgan",
        "JPMorgan Chase",
        "JPMorgan Chase & Co",
        "JPMorgan Chase & Co.",
        "JP Morgan",
        "J.P. Morgan",
        "JPM",
    ),
    ("MGM Resorts", "MGM Resorts International", "MGM"),
    ("PepsiCo", "Pepsi", "PEP"),
    ("Ulta Beauty", "Ulta"),
)


def financial_tokenize(text: str) -> list[str]:
    """Tokenize the report body or query for BM25, skipping the parser's metadata prefix.

    Case-fold tickers, amounts and acronyms as whole tokens. Drop boilerplate and
    single-letter noise while retaining single-digit figures.
    """
    body = _CONTEXT_PREFIX.sub("", text, count=1)
    return [
        term
        for term in _TOKEN.findall(body.casefold())
        if term not in _STOPWORDS and (len(term) > 1 or term.isdigit())
    ]


@dataclass(frozen=True)
class QueryMetadata:
    company: str | None = None
    fiscal_years: tuple[int, ...] = ()


def fiscal_years_in(query: str) -> tuple[int, ...]:
    years = set()
    for fy, calendar in _YEAR.findall(query):
        year = int(fy or calendar)
        if len(fy) == 2:
            year += 2000
        if 2015 <= year <= 2030:
            years.add(year)
    return tuple(sorted(years))


def _company_patterns(
    companies: Iterable[str | Chunk] | Mapping[str, str | None],
) -> list[tuple[re.Pattern[str], str]]:
    if isinstance(companies, Mapping):
        entries = companies.items()
    else:
        entries = {
            (entry.company, entry.ticker) if isinstance(entry, Chunk) else (entry, None)
            for entry in companies
        }
    aliases: dict[str, str] = {}

    def add(alias: str, company: str) -> None:
        aliases.setdefault(alias.casefold(), company)
        if match := re.fullmatch(r"(\d{1,5})\.hk", alias, re.IGNORECASE):
            code = match[1]
            aliases.setdefault(code.zfill(4), company)
            aliases.setdefault(f"{code.zfill(4)}.hk", company)
            aliases.setdefault(f"{int(code)}.hk", company)

    for company, ticker in sorted(entries, key=lambda item: (item[0], item[1] or "")):
        aliases[company.casefold()] = company
        add(_SUFFIX.sub("", company) or company, company)
        if ticker:
            add(ticker, company)
    for group in _ALIASES:
        company = next(
            (aliases[key.casefold()] for key in group if key.casefold() in aliases), None
        )
        if company is not None:
            for alias in group:
                add(alias, company)
    patterns = []
    for alias in sorted(aliases, key=lambda key: (-len(key), key)):
        words = r"\s+".join(map(re.escape, alias.split()))
        patterns.append((re.compile(rf"(?<!\w){words}(?!\w)", re.IGNORECASE), aliases[alias]))
    return patterns


def _extract(query: str, patterns: Sequence[tuple[re.Pattern[str], str]]) -> QueryMetadata:
    company = next((company for pattern, company in patterns if pattern.search(query)), None)
    return QueryMetadata(company, fiscal_years_in(query))


def extract_query_metadata(
    query: str,
    known_companies: Iterable[str | Chunk] | Mapping[str, str | None],
) -> QueryMetadata:
    """Accept indexed chunks, company names, or a company-to-ticker mapping."""
    return _extract(query, _company_patterns(known_companies))


def reciprocal_rank_fusion(
    rankings: Iterable[Sequence[RetrievalResult]],
    *,
    k: int = 60,
    top_k: int | None = None,
) -> list[RetrievalResult]:
    """Count each chunk once per ranking. Ties follow first appearance (dense list first)."""
    if k < 0:
        raise ValueError("RRF k must be nonnegative")
    scores: dict[str, float] = {}
    chunks: dict[str, Chunk] = {}
    for ranking in rankings:
        seen = set()
        for rank, hit in enumerate(ranking, 1):
            key = hit.chunk.chunk_id
            if key not in seen:
                seen.add(key)
                chunks.setdefault(key, hit.chunk)
                scores[key] = scores.get(key, 0.0) + 1.0 / (k + rank)
    ordered = sorted(scores, key=scores.__getitem__, reverse=True)
    if top_k is not None:
        ordered = ordered[: max(0, top_k)]
    return [
        RetrievalResult(chunk=chunks[key], score=scores[key], rank=rank)
        for rank, key in enumerate(ordered, 1)
    ]


class HybridRetriever:
    def __init__(self, store: VectorStore, chunks: Sequence[Chunk] | None = None) -> None:
        self.store = store
        self.chunks = chunks if chunks is not None else load_chunks(V2_COLLECTION)
        self._patterns = _company_patterns(self.chunks)
        corpus = [financial_tokenize(chunk.text) for chunk in self.chunks]
        self._bm25 = BM25Okapi(corpus) if any(corpus) else None
        del corpus

    def route_query(self, query: str) -> QueryMetadata:
        """Return the requested filter before candidate-count fallback."""
        return _extract(query, self._patterns)

    def sparse_search(
        self,
        query: str,
        *,
        top_k: int = 30,
        company: str | None = None,
        fiscal_years: Sequence[int] | None = None,
    ) -> list[RetrievalResult]:
        bm25 = self._bm25
        if bm25 is None or top_k <= 0:
            return []
        terms = [term for term in financial_tokenize(query) if term in bm25.idf]
        if not terms:
            return []
        vocabulary = set(terms)
        eligible = [
            i
            for i, chunk in enumerate(self.chunks)
            if (company is None or chunk.company == company)
            and (not fiscal_years or chunk.fiscal_year in fiscal_years)
            and not vocabulary.isdisjoint(bm25.doc_freqs[i])
        ]
        scores = bm25.get_batch_scores(terms, eligible)
        ordered = sorted(
            zip(eligible, scores, strict=True),
            key=lambda item: (-item[1], self.chunks[item[0]].chunk_id),
        )
        return [
            RetrievalResult(chunk=self.chunks[i], score=score, rank=rank)
            for rank, (i, score) in enumerate(ordered[:top_k], 1)
        ]

    def retrieve_with_meta(
        self,
        query: str,
        *,
        top_k: int = 5,
        query_vector: Sequence[float] | None = None,
        metadata: QueryMetadata | None = None,
    ) -> tuple[list[RetrievalResult], QueryMetadata]:
        """Return the results and the effective, hashable filter for semantic caching."""
        requested = metadata if metadata is not None else self.route_query(query)
        if top_k <= 0:
            return [], requested
        vector = self.store.embed_query(query) if query_vector is None else query_vector
        stages = [requested, QueryMetadata(requested.company), QueryMetadata()]
        if len(requested.fiscal_years) > 1:
            # The newest filing can also supply the comparative prior-year columns.
            stages.insert(0, QueryMetadata(requested.company, (max(requested.fiscal_years),)))
        for stage in dict.fromkeys(stages):
            dense = self.store.search(
                V2_COLLECTION,
                query_vector=vector,
                top_k=30,
                company=stage.company,
                fiscal_years=stage.fiscal_years,
            )
            sparse = self.sparse_search(
                query,
                top_k=30,
                company=stage.company,
                fiscal_years=stage.fiscal_years,
            )
            fused = reciprocal_rank_fusion((dense, sparse))
            if len(fused) >= 5:
                break
        return fused[:top_k], stage

    def retrieve(
        self,
        query: str,
        *,
        top_k: int = 5,
        query_vector: Sequence[float] | None = None,
        metadata: QueryMetadata | None = None,
    ) -> list[RetrievalResult]:
        results, _ = self.retrieve_with_meta(
            query, top_k=top_k, query_vector=query_vector, metadata=metadata
        )
        return results
