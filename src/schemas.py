"""Shared contracts for benchmark records, retrieval, answers and evaluation."""

from enum import StrEnum
from typing import Annotated, Literal, Self

from pydantic import (
    BaseModel,
    Field,
    FiniteFloat,
    JsonValue,
    NonNegativeInt,
    PositiveInt,
    model_validator,
)

NonEmpty = Annotated[str, Field(min_length=1)]
FiscalYear = Annotated[int, Field(ge=1000, le=9999)]
NonNegativeNumber = Annotated[FiniteFloat, Field(ge=0)]
Score = Annotated[FiniteFloat, Field(ge=0, le=1)]


class QuestionCategory(StrEnum):
    DIRECT_LOOKUP = "direct_lookup"
    NUMERICAL_REASONING = "numerical_reasoning"
    MULTI_HOP = "multi_hop"
    UNANSWERABLE = "unanswerable"


class FailureCategory(StrEnum):
    NONE = "none"
    RETRIEVAL_MISS = "retrieval_miss"
    TABLE_PARSE_ERROR = "table_parse_error"
    UNIT_MISMATCH = "unit_mismatch"
    ARITHMETIC_ERROR = "arithmetic_error"
    HALLUCINATION = "hallucination"
    FALSE_REFUSAL = "false_refusal"


class PipelineVersion(StrEnum):
    V1 = "v1"
    V2 = "v2"
    V3 = "v3"
    V4 = "v4"


class EvalSample(BaseModel):
    id: NonEmpty
    source: Literal["financebench", "hkex"]
    category: QuestionCategory
    question: NonEmpty
    doc_name: NonEmpty
    company: NonEmpty
    ticker: str | None = None
    fiscal_year: FiscalYear
    gold_answer: str
    gold_numeric: FiniteFloat | None = None
    unit: str | None = None
    formula_expression: str | None = None
    is_answerable: bool = True
    evidence_pages: list[PositiveInt] = Field(default_factory=list)
    evidence_text: str = ""


class Chunk(BaseModel):
    chunk_id: NonEmpty
    doc_name: NonEmpty
    company: NonEmpty
    ticker: str | None = None
    fiscal_year: FiscalYear
    page_num: PositiveInt
    chunk_type: Literal["text", "table"]
    text: NonEmpty


class RetrievalResult(BaseModel):
    chunk: Chunk
    rank: PositiveInt
    score: FiniteFloat


class TokenUsage(BaseModel):
    prompt_tokens: NonNegativeInt = 0
    completion_tokens: NonNegativeInt = 0
    total_tokens: NonNegativeInt = 0
    estimated_cost_usd: NonNegativeNumber | None = None

    @model_validator(mode="after")
    def _default_total(self) -> Self:
        if "total_tokens" not in self.model_fields_set:
            self.total_tokens = self.prompt_tokens + self.completion_tokens
        return self

    def __add__(self, other: "TokenUsage") -> "TokenUsage":
        cost = None
        if self.estimated_cost_usd is not None and other.estimated_cost_usd is not None:
            cost = self.estimated_cost_usd + other.estimated_cost_usd
        return TokenUsage(
            prompt_tokens=self.prompt_tokens + other.prompt_tokens,
            completion_tokens=self.completion_tokens + other.completion_tokens,
            total_tokens=self.total_tokens + other.total_tokens,
            estimated_cost_usd=cost,
        )


class Citation(BaseModel):
    doc_name: NonEmpty
    page_num: PositiveInt
    chunk_id: str | None = None
    evidence_text: str | None = None


class ToolCallTrace(BaseModel):
    name: NonEmpty
    arguments: dict[str, JsonValue]
    result: JsonValue = None
    error: str | None = None


class QueryResponse(BaseModel):
    version: PipelineVersion = PipelineVersion.V4
    answer: str
    numeric_value: FiniteFloat | None = None
    unit: str | None = None
    citations: list[Citation] = Field(default_factory=list)
    tool_calls: list[ToolCallTrace] = Field(default_factory=list)
    abstained: bool = False
    latency_ms: NonNegativeNumber
    cache_hit: bool = False
    token_usage: TokenUsage = Field(default_factory=TokenUsage)


class LLMJudgeOutput(BaseModel):
    faithfulness: Score
    answer_correctness: Score
    failure_category: FailureCategory
    reason: str
