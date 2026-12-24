"""Two smoke tests: the pipeline returns schema objects, and the schemas reject bad input."""

import pytest
from pydantic import ValidationError

from schemas import PreprocessResult, RankedPayload, RankedResult
from text.preprocess_text import preprocess_text


def test_preprocess_returns_schema_for_both_languages():
    english = preprocess_text("How do I install Pythn packages?")
    assert isinstance(english, PreprocessResult)
    assert english.language == "en"
    assert english.tokens
    assert english.tokens_no_stopwords
    assert english.analysis  # POS/lemma/NER/WSD rows for English
    assert any(fix.corrected.lower() == "python" for fix in english.spell_corrections)

    arabic = preprocess_text("ما هو أفضل محرك بحث للغة العربية؟")
    assert isinstance(arabic, PreprocessResult)
    assert arabic.language == "ar"
    assert arabic.tokens
    assert arabic.analysis == []  # analysis is English-only


def test_schemas_reject_bad_values():
    with pytest.raises(ValidationError):
        PreprocessResult(language="fr")
    with pytest.raises(ValidationError):
        RankedResult(rank=0, rank_mode="dense")
    with pytest.raises(ValidationError):
        RankedPayload(query="q", effective_query="q", mode="hybrid", reason="r")

    payload = RankedPayload(
        query="q",
        effective_query="q",
        mode="dense",
        reason="question_or_understanding",
        results=[RankedResult(rank=1, title="t", score=0, rank_mode="dense")],
    )
    assert payload.best_match is payload.results[0]
    assert payload.results[0].score == 0.0
