""" Text preprocessing pipeline for bilingual (Arabic & English) search engine queries. """

from importlib.resources import files
import html
import re
import unicodedata

import spacy
from ar_corrector.corrector import Corrector
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer, WordNetLemmatizer
from nltk.tokenize import word_tokenize
from nltk.wsd import lesk
from symspellpy import SymSpell, Verbosity

from schemas import PreprocessResult, SpellCorrection, WordAnalysis


# Compiled Patterns
_URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
_TAG_RE = re.compile(r"</?[a-zA-Z][^>]*>")
_NOISE_RE = re.compile(r"[^\w\s.+/#$-]", re.UNICODE)
_WS_RE = re.compile(r"\s+")

_ARABIC_RE = re.compile(r"[\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF]")
_ARABIC_WORD_RE = re.compile(r"[\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF]+")
_LATIN_RE = re.compile(r"[A-Za-z]")
_LATIN_WORD_RE = re.compile(r"[A-Za-z]+")
_TOKEN_SPLIT_RE = re.compile(r"\w+|[^\w\s]|\s+")


# Module-Level Resources (Loaded Once)
_STOPWORDS: dict[str, set[str]] = {"en": set(stopwords.words("english")), "ar": set(stopwords.words("arabic"))}
_STEMMER = PorterStemmer()
_LEMMATIZER = WordNetLemmatizer()

# English SymSpell
_SYM_SPELL = SymSpell(max_dictionary_edit_distance=2, prefix_length=7)
_DICT_PATH = files("symspellpy") / "frequency_dictionary_en_82_765.txt"
_SYM_SPELL.load_dictionary(str(_DICT_PATH), term_index=0, count_index=1)

_TECH_TERMS = ("python", "sqlite", "fts5", "bm25", "sql", "json", "api")
for _term in _TECH_TERMS:
    _SYM_SPELL.create_dictionary_entry(_term, 1_000_000)

# Arabic Corrector & spaCy NER/POS model
_AR_CORRECTOR = Corrector()
_NLP_EN = spacy.load("en_core_web_sm")


# Individual Pipeline Functions
def clean_text(text: str | None) -> str:
    """Unescape HTML, normalize Unicode, drop URLs/HTML tags, and collapse spaces."""
    if not text:
        return ""

    text = unicodedata.normalize("NFKC", html.unescape(text))
    text = _URL_RE.sub(" ", text)
    text = _TAG_RE.sub(" ", text)
    text = _NOISE_RE.sub(" ", text)

    tokens = [tok.strip(".,:;!?()[]{}\"'") for tok in text.split()]
    return _WS_RE.sub(" ", " ".join(t for t in tokens if t)).strip()


def detect_lang(text: str | None, *, fallback: str = "en") -> str:
    """Return 'ar' or 'en' based on dominant script."""
    if not text:
        return fallback

    ar_count = len(_ARABIC_RE.findall(text))
    en_count = len(_LATIN_RE.findall(text))

    if ar_count == 0 and en_count == 0:
        return fallback
    return "ar" if ar_count >= en_count else "en"


def _correct_spelling(text: str | None) -> tuple[str, list[SpellCorrection]]:
    """Correct spelling and report which tokens changed.

    Returns the corrected text plus one SpellCorrection per token that a
    corrector actually rewrote, so the change is visible downstream.
    """
    if not text:
        return "", []

    tokens = _TOKEN_SPLIT_RE.findall(text)
    corrected_tokens: list[str] = []
    corrections: list[SpellCorrection] = []

    for token in tokens:
        if not token.isalpha():
            corrected_tokens.append(token)
            continue

        if _ARABIC_WORD_RE.fullmatch(token):
            res = _AR_CORRECTOR.spell_correct(token, 1)
            fixed = res[0][0] if isinstance(res, list) and res else token

        elif _LATIN_WORD_RE.fullmatch(token):
            suggestions = _SYM_SPELL.lookup(
                token,
                Verbosity.TOP,
                max_edit_distance=2,
                transfer_casing=True,
            )
            fixed = suggestions[0].term if suggestions else token

        else:
            corrected_tokens.append(token)
            continue

        if fixed != token:
            corrections.append(SpellCorrection(original=token, corrected=fixed))
        corrected_tokens.append(fixed)

    return "".join(corrected_tokens), corrections


def correct_spelling(text: str | None) -> str:
    """Correct Arabic (ar_corrector) and English (SymSpell) spelling while keeping spacing."""
    return _correct_spelling(text)[0]


def tokenize(text: str | None) -> list[str]:
    """Tokenize text using NLTK word_tokenize."""
    if not text:
        return []
    return word_tokenize(text)


def remove_stopwords(tokens: list[str], lang: str = "en") -> list[str]:
    """Drop stopwords for the given language ('en' or 'ar') and keep alphanumeric tokens."""
    stop = _STOPWORDS.get(lang, _STOPWORDS["en"])
    return [t for t in tokens if t.lower() not in stop and t.isalnum()]


def stem(tokens: list[str]) -> list[str]:
    """Apply Porter stemming to English tokens."""
    return [_STEMMER.stem(t.lower()) for t in tokens]


def lemmatize(tokens: list[str]) -> list[str]:
    """Apply WordNet lemmatization (verb then noun) to English tokens."""
    return [
        _LEMMATIZER.lemmatize(_LEMMATIZER.lemmatize(t.lower(), "v"), "n")
        for t in tokens
    ]


def analyze_words(text: str | None, lang: str = "en") -> list[WordAnalysis]:
    """Return per-word POS tag, lemma, NER label (e.g. PERSON, ORG) and meaning (WSD)."""
    if not text or lang != "en":
        return []

    doc = _NLP_EN(text)
    context = [tok.text.lower() for tok in doc if tok.is_alpha]

    results: list[WordAnalysis] = []
    for tok in doc:
        if tok.is_space or tok.is_punct:
            continue

        entity = tok.ent_type_ or None
        meaning = None

        if not entity and tok.pos_ in {"NOUN", "VERB", "ADJ", "ADV"}:
            synset = lesk(context, tok.lemma_.lower())
            if synset:
                meaning = synset.definition()

        results.append(
            WordAnalysis(
                word=tok.text,
                lemma=tok.lemma_ or "",
                pos=tok.pos_ or "",
                entity=entity,
                meaning=meaning,
            )
        )

    return results


# Unified Pipeline Function (Call This Before Passing to Agent)
def preprocess_text(text: str | None, *, do_spell_check: bool = True, do_analysis: bool = True) -> PreprocessResult:
    """
    Run the full preprocessing pipeline and return both original and processed data
    for downstream search / agent consumption.
    """
    original = text or ""
    cleaned = clean_text(original)
    lang = detect_lang(cleaned)

    if do_spell_check:
        corrected, spell_corrections = _correct_spelling(cleaned)
    else:
        corrected, spell_corrections = cleaned, []

    tokens = tokenize(corrected)
    tokens_no_stopwords = remove_stopwords(tokens, lang=lang)

    if lang == "en":
        stems = stem(tokens_no_stopwords)
        lemmas = lemmatize(tokens_no_stopwords)
        analysis = analyze_words(corrected, lang="en") if do_analysis else []
    else:
        stems = []
        lemmas = []
        analysis = []

    return PreprocessResult(
        original_text=original,
        cleaned_text=cleaned,
        corrected_text=corrected,
        language=lang,
        tokens=tokens,
        tokens_no_stopwords=tokens_no_stopwords,
        stems=stems,
        lemmas=lemmas,
        analysis=analysis,
        spell_corrections=spell_corrections,
    )


# test preprocess_text function
# sample_en = "Elon Musk visitted the rivr bank using Pythn API! https://example.com"
# sample_ar = "محرك البث سريع جدا للبحث في قواعد البيانات"

# print("=== English ===")
# print(preprocess_text(sample_en))
# print("\n=== Arabic ===")
# print(preprocess_text(sample_ar))