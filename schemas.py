"""
schemas.py
The typed contracts every stage of the pipeline shares, and the one place
runtime settings are read.

Only pydantic and pydantic-settings are imported here, so preprocessing,
search, ranking and the agent can all import this module without cycles.
"""

from functools import lru_cache
from typing import Any, Literal
from pydantic import BaseModel, Field, computed_field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

Language = Literal["ar", "en"]
RankMode = Literal["dense", "bm25s"]


class Settings(BaseSettings):
    """Runtime configuration, parsed once per process from environment variables.

    Variable names are the field names, case-insensitive: OPENROUTER_API_KEY,
    DEFAULT_MODEL, MAX_RESULTS, TOP_K, LLM_TIMEOUT_SECONDS, and so on.
    """

    model_config = SettingsConfigDict(case_sensitive=False, extra="ignore")

    openrouter_api_key: str = ""
    openrouter_base_url: str = "https://openrouter.ai/api/v1"
    default_model: str = "openrouter/free"
    llm_timeout_seconds: float = Field(default=45.0, gt=0)
    search_timeout_seconds: int = Field(default=10, gt=0)
    max_results: int = Field(default=10, ge=1, le=50)
    top_k: int = Field(default=5, ge=1, le=50)
    max_tool_steps: int = Field(default=4, ge=1, le=10)
    dense_model_name: str = "intfloat/multilingual-e5-small"
    bm25_method: str = "lucene"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the process-wide Settings object; the environment is read once."""
    return Settings()


class SpellCorrection(BaseModel):
    """One token whose spelling a corrector changed."""

    original: str
    corrected: str


class WordAnalysis(BaseModel):
    """Per-word English analysis: POS tag, lemma, NER label, WordNet sense."""

    word: str
    lemma: str = ""
    pos: str = ""
    entity: str | None = None
    meaning: str | None = None


class PreprocessResult(BaseModel):
    """Everything the preprocessing stage produces for one query."""

    original_text: str = ""
    cleaned_text: str = ""
    corrected_text: str = ""
    language: Language = "en"
    tokens: list[str] = Field(default_factory=list)
    tokens_no_stopwords: list[str] = Field(default_factory=list)
    stems: list[str] = Field(default_factory=list)
    lemmas: list[str] = Field(default_factory=list)
    analysis: list[WordAnalysis] = Field(default_factory=list)
    spell_corrections: list[SpellCorrection] = Field(default_factory=list)

    @field_validator("language", mode="before")
    @classmethod
    def _normalize_language(cls, value: object) -> object:
        """Accept 'EN'/'Ar'; anything outside {ar, en} still fails validation."""
        return value.strip().lower() if isinstance(value, str) else value


class SearchResult(BaseModel):
    """One normalized web result, as returned by the search tool."""

    title: str = ""
    text: str = ""
    url: str = ""

    @field_validator("title", "text", "url", mode="before")
    @classmethod
    def _strip(cls, value: object) -> object:
        return value.strip() if isinstance(value, str) else value

    @property
    def combined_text(self) -> str:
        """Title and snippet as one string: what the rankers score."""
        return f"{self.title}. {self.text}".strip()


class RankedResult(BaseModel):
    """A candidate after ranking: 1-based rank, score, and the mode that scored it."""

    rank: int = Field(ge=1, description="1-based position after ranking")
    title: str = ""
    text: str = ""
    url: str = ""
    score: float = 0.0
    rank_mode: RankMode
    metadata: dict[str, Any] | None = None


class RankedPayload(BaseModel):
    """The ranking stage's full answer: chosen mode, why, and the ordered results."""

    query: str
    effective_query: str
    mode: RankMode
    reason: str
    results: list[RankedResult] = Field(default_factory=list)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def best_match(self) -> RankedResult | None:
        """Top result, kept as a field so existing tool JSON keeps its shape."""
        return self.results[0] if self.results else None


class AgentResponse(BaseModel):
    """One complete agent run, from the query to the answer and its evidence."""

    query: str
    answer: str
    model_used: str
    preprocessed: PreprocessResult
    raw_results: list[SearchResult] = Field(default_factory=list)
    ranked_payload: RankedPayload | None = None
    tool_trace: list[dict[str, Any]] = Field(default_factory=list)
