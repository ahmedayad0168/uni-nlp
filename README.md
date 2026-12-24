---
title: Bilingual Search Agent
emoji: 🔎
colorFrom: indigo
colorTo: purple
sdk: gradio
app_file: app.py
pinned: false
---

# Bilingual Search Agent (Arabic & English)

A small research assistant for Arabic, English and mixed queries. It cleans and
normalizes the question, searches the web, ranks what comes back, and writes a
grounded answer with citations. It works without an API key too: the same
pipeline runs and you get the ranked evidence instead of a written answer.

## Pipeline in four lines

1. **Preprocess** (`text/preprocess_text.py`) - unescape and normalize, detect
   the language, spell-correct (SymSpell for English, `ar_corrector` for
   Arabic), tokenize, drop stopwords, Porter stem, WordNet lemmatize, and for
   English add POS tags, NER labels and WordNet sense definitions.
2. **Retrieve** (`search/search_tool.py`) - DuckDuckGo via `ddgs`, normalized to
   `{title, text, url}`.
3. **Rank** (`text/matching.py`) - BM25S (lexical, with Arabic normalization) or
   dense embeddings (`intfloat/multilingual-e5-small`), picked automatically from
   the query or forced from the sidebar.
4. **Answer** (`llm/agent.py`) - free OpenRouter models with tool calling write
   the answer from the ranked evidence; if a model or the tools fail, the
   deterministic pipeline returns the evidence instead.

## Layout

```
app.py                 Streamlit chat UI
schemas.py             pydantic models shared by every stage + Settings
llm/agent.py           orchestration: preprocess -> search -> rank -> LLM
llm/provider.py        OpenRouter client with free-model fallback
llm/system_prompt.py   system prompt and tool contracts
search/search_tool.py  DuckDuckGo wrapper
text/preprocess_text.py  cleaning, language detection, spelling, tokens, NER/WSD
text/matching.py       BM25S and dense ranking
```

## Quickstart

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# NLTK corpora (the spaCy model is installed by requirements.txt)
python -c "import nltk; [nltk.download(p) for p in ('stopwords','punkt','punkt_tab','wordnet','omw-1.4')]"

export OPENROUTER_API_KEY=sk-or-...   # optional, see below
streamlit run app.py
```

Open http://localhost:8501. You can also paste the key into the sidebar instead
of exporting it.

Without `OPENROUTER_API_KEY` the app still starts and answers: it runs the full
preprocess / search / rank pipeline and shows the ranked results, and the chat
says plainly that no LLM was used.

`pytest -q` runs the two smoke tests in `tests/` (schema validation, and
preprocessing returning a `PreprocessResult` for English and Arabic).

The first dense (embedding) query downloads `intfloat/multilingual-e5-small`
(about 450 MB) into the Hugging Face cache. After that it loads from disk.

## Docker

```bash
docker build -t bilingual-search-agent .
docker run --rm -p 8501:8501 --env-file .env bilingual-search-agent
```

Then open http://localhost:8501. The image installs CPU-only PyTorch from the
PyTorch CPU index, runs as the non-root user `app`, exposes 8501, and has a
`HEALTHCHECK` on Streamlit's `/_stcore/health` endpoint. Give the container at
least 3 GB of memory (see Limitations).

To keep the embedding model inside the image instead of downloading it on the
first query, add this before `USER app` in the Dockerfile:

```dockerfile
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('intfloat/multilingual-e5-small')"
```

## Environment variables

| Variable | Required | What it does |
| --- | --- | --- |
| `OPENROUTER_API_KEY` | no | Enables LLM answers. Read from the environment or typed in the sidebar. Without it the app answers from the deterministic pipeline. |
| `HF_HOME` | no | Where the embedding model is cached. The image sets it to `/home/app/.cache/huggingface`. |
| `NLTK_DATA` | no | Where the NLTK corpora live. The image sets it to `/usr/local/share/nltk_data`. |

Copy `.env.example` to `.env` for the key. `docker run --env-file .env` passes it
to the container; in a local shell use `export OPENROUTER_API_KEY=...`. The app
does not load `.env` by itself, so a plain `streamlit run` needs the exported
variable or the sidebar field.

## Limitations

- **Memory.** Budget about 2.5-3 GB for the container. `ar_corrector` loads a
  148 MB Arabic n-gram pickle that expands to well over 1 GB in memory at
  import, and the dense ranker adds roughly 1 GB once torch and the embedding
  model are loaded. A 512 MB or 1 GB instance will be killed by the OOM killer
  during startup.
- **Free models.** OpenRouter free tiers are rate limited and the smaller ones
  handle tool calling poorly. When they fail, the fallback answer is the ranked
  evidence, which is shorter and less fluent.
- **Search.** DuckDuckGo rate-limits. When it does, `ddgs_search` returns an
  empty list and the answer says no results were retrieved.
- **No page fetching.** Ranking and answers use result snippets only; full pages
  are never fetched, so a snippet can miss the point of a page.
- **Arabic depth.** Stemming, lemmatization and NER/WSD run for English only.
  Arabic gets normalization, stopword removal and lexical matching.
- **No authentication.** Anyone who can reach the Streamlit page can use it and
  spend your OpenRouter quota. Put it behind a proxy or Streamlit
  authentication before exposing it publicly.

## Status

The code path, dependencies and the keyless run have been tested (see the
project notes). The Dockerfile has not been built on a machine with Docker yet:
run `docker build` once and fix anything it reports before you publish the
image.
