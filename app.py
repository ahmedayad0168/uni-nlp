"""
app.py
Streamlit UI for the Bilingual (Arabic & English) Search Agent.
"""

from __future__ import annotations

import os

import streamlit as st

# Streamlit Community Cloud hands secrets over through st.secrets, not the
# process environment. Copy them across before anything reads Settings, so the
# same code works locally with a .env file and on Cloud with app secrets.
try:
    for _secret_key, _secret_value in st.secrets.items():
        os.environ.setdefault(str(_secret_key), str(_secret_value))
except Exception:
    pass  # no secrets configured locally is fine

from llm.agent import BilingualSearchAgent
from llm.provider import FREE_OPENROUTER_MODELS, OpenRouterProvider
from llm.system_prompt import build_system_prompt
from schemas import get_settings

st.set_page_config(
    page_title="Bilingual Search Agent",
    page_icon="🔎",
    layout="wide",
)


@st.cache_resource(show_spinner=False, max_entries=8)
def get_agent(api_key: str, model: str, max_results: int, top_k: int) -> BilingualSearchAgent:
    """Build the agent once per (key, model, sizes) instead of on every message.

    Keeps the OpenRouter client and the ranking resources alive between reruns,
    so a new chat message does not rebuild them. Without a key the provider is
    None and the agent answers through the deterministic pipeline.
    """
    provider = OpenRouterProvider(api_key=api_key, model=model) if api_key else None
    return BilingualSearchAgent(
        provider=provider,
        max_results=max_results,
        top_k=top_k,
    )


# One settings read per process; the sliders below start from these values.
settings = get_settings()

st.title("🔎 Bilingual Search Agent (Arabic & English)")
st.caption("Preprocessing → DuckDuckGo Retrieval → Dense (multilingual-e5-small) / BM25S Ranking → OpenRouter Free LLM")

# Sidebar configuration
with st.sidebar:
    st.header("Settings")
    api_key = st.text_input(
        "OpenRouter API Key",
        value=settings.openrouter_api_key,
        type="password",
        help="Uses OPENROUTER_API_KEY from environment if left prefilled.",
    )
    selected_model = st.selectbox(
        "Free Model",
        options=list(FREE_OPENROUTER_MODELS),
        index=0,
    )
    force_mode = st.selectbox(
        "Ranking Mode",
        options=["auto", "dense", "bm25s"],
        index=0,
    )
    max_results = st.slider(
        "DDGS Candidates",
        min_value=5,
        max_value=15,
        value=min(max(settings.max_results, 5), 15),
    )
    top_k = st.slider(
        "Ranked Results Kept",
        min_value=1,
        max_value=10,
        value=min(max(settings.top_k, 1), 10),
    )
    do_spell_check = st.checkbox("Spell Correction", value=True)
    do_analysis = st.checkbox("NER & WSD (English)", value=True)

    with st.expander("System Prompt"):
        st.code(build_system_prompt(max_results=max_results, top_k=top_k), language="markdown")

    if st.button("Clear Chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

if "messages" not in st.session_state:
    st.session_state.messages = []

# Render conversation history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

query = st.chat_input("Ask a question or enter keywords (English / العربية)...")

if query:
    st.session_state.messages.append({"role": "user", "content": query})
    with st.chat_message("user"):
        st.markdown(query)

    with st.chat_message("assistant"):
        if not api_key.strip():
            st.info(
                "No OpenRouter API key set: this answer comes from the deterministic "
                "pipeline (preprocess → DuckDuckGo → ranking), not from an LLM. "
                "Add a key in the sidebar for a synthesized answer."
            )
        with st.spinner("Preprocessing, searching, ranking, and synthesizing..."):
            agent = get_agent(api_key.strip(), selected_model, max_results, top_k)
            mode_arg = None if force_mode == "auto" else force_mode
            history_arg = [
                {"role": m["role"], "content": m["content"]}
                for m in st.session_state.messages[:-1]
            ]

            try:
                result = agent.run(
                    query,
                    force_mode=mode_arg,
                    do_spell_check=do_spell_check,
                    do_analysis=do_analysis,
                    chat_history=history_arg,
                )
            except Exception as exc:
                st.error(f"Agent run failed: {exc}")
                st.stop()

            st.markdown(result.answer)

            # Metrics strip
            ranked = result.ranked_payload
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Language", result.preprocessed.language)
            c2.metric("Rank Mode", ranked.mode if ranked else "-")
            c3.metric("Candidates", len(result.raw_results))
            c4.metric("Model", result.model_used.split("/")[-1])

            tab_ranked, tab_prep, tab_raw = st.tabs(["Ranked Results", "Preprocessing", "Raw DDGS"])
            with tab_ranked:
                for item in (ranked.results if ranked else []):
                    st.markdown(
                        f"**#{item.rank} — {item.title or 'Untitled'}** "
                        f"(`{item.rank_mode}` | score: `{item.score:.4f}`)"
                    )
                    if item.url:
                        st.caption(item.url)
                    st.write(item.text)
                    st.divider()

            with tab_prep:
                st.json(result.preprocessed.model_dump())

            with tab_raw:
                st.json([item.model_dump() for item in result.raw_results])

    st.session_state.messages.append({"role": "assistant", "content": result.answer})
