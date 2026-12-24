"""
matching.py
Rank LLM-provided search/candidate results for English & Arabic using either:
- "dense" : multilingual semantic similarity (default: intfloat/multilingual-e5-small)
- "bm25s" : lexical/BM25S matching with Arabic normalization for exact/nearby words

Exposes one unified agent tool: match_and_rank_tool(...) -> RankedPayload
"""

import re
from typing import Any
import bm25s
import numpy as np
from sentence_transformers import SentenceTransformer

from schemas import (
    PreprocessResult,
    RankMode,
    RankedPayload,
    RankedResult,
    SearchResult,
    get_settings,
)

_QUESTION_START_RE = re.compile(
    r"^\s*(who|what|when|where|why|how|which|can|could|should|would|is|are|do|does|did|explain|summarize|compare|"
    r"ما(?:\s+هو|\s+هي|\s+هم)?|ماذا|كيف(?:\s+يمكن)?|لماذا|متى|أين|هل|اشرح|قارن|لخص)\b",
    re.IGNORECASE)
_QUOTED_RE = re.compile(r'["“][^"”]+["”]')
_CODE_OR_ID_RE = re.compile(r"\b(?:[A-Z]{2,}[-_]\d+|0x[0-9a-fA-F]+|v?\d+\.\d+(?:\.\d+)?|ERR_[A-Z0-9_]+|HTTP\s*\d{3})\b")

_AR_DIACRITICS_RE = re.compile(r"[\u064B-\u065F\u0670]")
_AR_TOKEN_RE = re.compile(r"[\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF]+|[A-Za-z0-9_+#.-]+")
_AR_WORD_RE = re.compile(r"[\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF]+")

_AR_STOPWORDS = {
    "في", "من", "على", "إلى", "الى", "عن", "مع", "هذا", "هذه", "ذلك", "تلك",
    "التي", "الذي", "الذين", "هو", "هي", "هم", "كان", "كانت", "ما", "ماذا",
    "لم", "لن", "لا", "قد", "او", "أو", "و", "ثم", "حتى", "بين", "كل", "بعد", "قبل",
}
_EN_STOPWORDS = {
    "the", "a", "an", "is", "are", "was", "were", "to", "of", "in", "on",
    "for", "and", "or", "with", "as", "by", "at", "from", "that", "this",
}


def normalize_arabic(text: str) -> str:
    """Normalize Arabic letters/diacritics so lexical matching handles variants."""
    text = _AR_DIACRITICS_RE.sub("", text)
    text = re.sub(r"[إأآا]", "ا", text)
    text = re.sub(r"ى", "ي", text)
    text = re.sub(r"ة", "ه", text)
    return text


def _lexical_tokenize(texts: list[str]) -> list[list[str]]:
    """Lightweight bilingual tokenizer for BM25S (normalizes Arabic, keeps codes)."""
    tokenized: list[list[str]] = []
    for text in texts:
        raw_tokens = _AR_TOKEN_RE.findall((text or "").lower())
        cleaned: list[str] = []
        for tok in raw_tokens:
            if _AR_WORD_RE.fullmatch(tok):
                norm = normalize_arabic(tok)
                if norm and norm not in _AR_STOPWORDS:
                    cleaned.append(norm)
            else:
                if tok not in _EN_STOPWORDS:
                    cleaned.append(tok)
        tokenized.append(cleaned)
    return tokenized


def normalize_results(results: list[SearchResult | dict[str, Any] | str]) -> list[SearchResult]:
    """Convert dicts, strings, or SearchResult items from the LLM into a uniform list."""
    normalized: list[SearchResult] = []
    for item in results or []:
        if isinstance(item, SearchResult):
            normalized.append(item)
        elif isinstance(item, str):
            text = item.strip()
            if text:
                normalized.append(SearchResult(title="", text=text))
        elif isinstance(item, dict):
            title = str(item.get("title") or "").strip()
            text = str(item.get("text") or item.get("snippet") or item.get("body") or item.get("content") or "").strip()
            url = str(item.get("url") or item.get("href") or item.get("link") or "").strip()
            if title or text:
                normalized.append(SearchResult(title=title, text=text, url=url))
    return normalized


def select_ranking_mode(query: str, preprocessed: PreprocessResult | None = None, *, 
                        force_mode: RankMode | None = None) -> tuple[RankMode, str]:
    """Pick 'dense' for questions/understanding or 'bm25s' for exact/nearby words."""
    if force_mode in ("dense", "bm25s"):
        return force_mode, "forced_by_caller"

    q = (query or "").strip()
    if not q:
        return "dense", "empty_query_default"

    if _QUOTED_RE.search(q):
        return "bm25s", "exact_quoted_phrase"
    if _CODE_OR_ID_RE.search(q):
        return "bm25s", "error_code_or_version_token"

    words = re.findall(r"[\w#+.-]+", q, flags=re.UNICODE)
    if len(words) <= 3 and "?" not in q and "؟" not in q and not _QUESTION_START_RE.search(q):
        return "bm25s", "short_keyword_query"

    if "?" in q or "؟" in q or _QUESTION_START_RE.search(q):
        return "dense", "question_or_understanding"

    if preprocessed is not None and len(words) <= 5:
        if any(item.entity for item in preprocessed.analysis):
            return "bm25s", "entity_lookup"

    return "dense", "conceptual_or_long_text"


class ResultMatcher:
    """Ranks LLM-supplied English/Arabic results using BM25S or compact multilingual Dense embeddings."""
    def __init__(self, *, dense_model_name: str | None = None, 
                 bm25_method: str | None = None, device: str | None = None, ) -> None:
        settings = get_settings()
        self.dense_model_name = dense_model_name or settings.dense_model_name
        self.bm25_method = bm25_method or settings.bm25_method
        self._device = device
        self._dense_model: SentenceTransformer | None = None 
    @property
    def dense_model(self) -> SentenceTransformer:
        if self._dense_model is None:
            self._dense_model = SentenceTransformer(self.dense_model_name, device= self._device)
        return self._dense_model

    def rank_bm25s(self, query: str, results: list[SearchResult], *, top_k: int = 5) -> list[RankedResult]:
        if not results:
            return []

        corpus = [r.combined_text for r in results]
        corpus_tokens = _lexical_tokenize(corpus)
        query_tokens = _lexical_tokenize([query])

        if not query_tokens[0]:
            query_tokens = [query.lower().split() or [query.lower()]]

        retriever = bm25s.BM25(corpus=results, method=self.bm25_method)
        retriever.index(corpus_tokens, show_progress=False)

        k = min(top_k, len(results))
        retrieved_docs, scores = retriever.retrieve(query_tokens, k=k, show_progress=False)

        return [
            RankedResult(
                rank=position,
                title=doc.title,
                text=doc.text,
                url=doc.url,
                score=float(score),
                rank_mode="bm25s",
            )
            for position, (doc, score) in enumerate(zip(retrieved_docs[0], scores[0]), start=1)
        ]

    def rank_dense(self, query: str, results: list[SearchResult], *, top_k: int = 5) -> list[RankedResult]:
        if not results:
            return []

        is_e5 = "e5" in self.dense_model_name.lower()
        corpus = [f"passage: {r.combined_text}" if is_e5 else r.combined_text for r in results]
        formatted_query = f"query: {query}" if is_e5 else query

        doc_embs = self.dense_model.encode(corpus, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False)
        query_emb = self.dense_model.encode([formatted_query], normalize_embeddings=True, 
                                            convert_to_numpy=True, show_progress_bar=False)

        sims = np.asarray(doc_embs @ query_emb.T).reshape(-1)
        order = np.argsort(-sims)[: min(top_k, len(results))]

        return [
            RankedResult(
                rank=position,
                title=results[int(idx)].title,
                text=results[int(idx)].text,
                url=results[int(idx)].url,
                score=float(sims[int(idx)]),
                rank_mode="dense",
            )
            for position, idx in enumerate(order, start=1)
        ]

    def rank(self, query: str, results: list[SearchResult | dict[str, Any] | str], *, 
             preprocessed: PreprocessResult | None = None, top_k: int = 5, 
             force_mode: RankMode | None = None) -> RankedPayload:
        items = normalize_results(results)
        mode, reason = select_ranking_mode(query, preprocessed, force_mode=force_mode)

        effective_query = query
        if preprocessed is not None and mode == "dense" and not _QUOTED_RE.search(query):
            effective_query = preprocessed.corrected_text or query

        if mode == "bm25s":
            ranked = self.rank_bm25s(effective_query, items, top_k=top_k)
        else:
            ranked = self.rank_dense(effective_query, items, top_k=top_k)

        return RankedPayload(
            query=query,
            effective_query=effective_query,
            mode=mode,
            reason=reason,
            results=ranked,
        )


# Tool Function for the Agent
_DEFAULT_MATCHER = ResultMatcher()
def match_and_rank_tool(query: str, llm_results: list[SearchResult | dict[str, Any] | str], *, 
                        preprocessed: PreprocessResult | None = None, top_k: int = 5, 
                        force_mode: RankMode | None = None ) -> RankedPayload:
    """
    Agent tool: takes user/preprocessed query + results returned by the LLM,
    picks 'dense' (understanding/questions) or 'bm25s' (exact/nearby words),
    and returns the best match and ranked list for English & Arabic.
    """
    return _DEFAULT_MATCHER.rank(query=query, results=llm_results, preprocessed=preprocessed, top_k=top_k, force_mode=force_mode)
