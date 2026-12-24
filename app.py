"""
app.py
Gradio UI for the Bilingual (Arabic & English) Search Agent.

Same pipeline as before, only the interface changed: Gradio instead of
Streamlit, so the app runs on a free Hugging Face Space (SDK: Gradio).
"""

from __future__ import annotations

import os

# ZeroGPU Spaces require two things at import time: the `spaces` package must be
# imported before anything that touches CUDA (torch, via sentence-transformers),
# and at least one @spaces.GPU function must exist. This app runs on CPU, so the
# function below is only there to satisfy the platform check and is never called.
try:
    import spaces

    @spaces.GPU
    def _zerogpu_ready() -> str:
        """Placeholder GPU function required by ZeroGPU Spaces at startup."""
        return "ok"

except Exception:  # not on a ZeroGPU Space (local run, CPU Space, Docker)
    pass

# Everything here runs on CPU, but ZeroGPU's torch reports a CUDA device, so
# sentence-transformers would try to use it and hit ZeroGPU's CUDA emulation.
# Hiding the GPU keeps torch on CPU. Must happen before torch is imported.
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import nltk

# The Space image ships no NLTK data, so fetch the corpora the pipeline needs
# before text.preprocess_text is imported (it reads stopwords at import time).
for _pkg in ("stopwords", "punkt", "punkt_tab", "wordnet", "omw-1.4"):
    try:
        nltk.download(_pkg, quiet=True)
    except Exception:  # noqa: BLE001 - a missing corpus surfaces in the UI, not here
        pass

import gradio as gr

from llm.agent import BilingualSearchAgent
from llm.provider import FREE_OPENROUTER_MODELS, OpenRouterProvider
from llm.system_prompt import build_system_prompt
from schemas import get_settings

settings = get_settings()
MODELS = list(FREE_OPENROUTER_MODELS)

# One agent per (key, model, sizes). Building it once keeps the OpenRouter
# client and the ranking resources alive between requests.
_AGENTS: dict[tuple, BilingualSearchAgent] = {}


def get_agent(api_key: str, model: str, max_results: int, top_k: int) -> BilingualSearchAgent:
    key = (api_key, model, int(max_results), int(top_k))
    agent = _AGENTS.get(key)
    if agent is None:
        if len(_AGENTS) >= 8:
            _AGENTS.clear()
        provider = OpenRouterProvider(api_key=api_key, model=model) if api_key else None
        agent = BilingualSearchAgent(provider=provider, max_results=int(max_results), top_k=int(top_k))
        _AGENTS[key] = agent
    return agent


def _ranked_markdown(ranked) -> str:
    if not ranked or not ranked.results:
        return "_No ranked results._"
    blocks = []
    for item in ranked.results:
        head = f"### #{item.rank} — {item.title or 'Untitled'}"
        meta = f"`{item.rank_mode}` · score `{item.score:.4f}`"
        lines = [head, meta]
        if item.url:
            lines.append(f"<{item.url}>")
        lines.append("")
        lines.append(item.text or "")
        blocks.append("\n".join(lines))
    return "\n\n---\n\n".join(blocks)


def run_search(
    query: str,
    api_key: str,
    model: str,
    force_mode: str,
    max_results: int,
    top_k: int,
    do_spell_check: bool,
    do_analysis: bool,
):
    """Run one query and return (answer, ranked, preprocessing, raw)."""
    query = (query or "").strip()
    if not query:
        return "Type a question first.", "", {}, []

    api_key = (api_key or "").strip()
    note = ""
    if not api_key:
        note = (
            "> No OpenRouter API key set, so this answer comes from the deterministic "
            "pipeline (preprocess → DuckDuckGo → ranking), not from an LLM.\n\n"
        )

    try:
        agent = get_agent(api_key, model, max_results, top_k)
        mode_arg = None if force_mode in (None, "auto") else force_mode
        result = agent.run(
            query,
            force_mode=mode_arg,
            do_spell_check=bool(do_spell_check),
            do_analysis=bool(do_analysis),
        )
    except Exception as exc:  # noqa: BLE001 - surface the failure in the UI
        return f"**Agent run failed:** `{exc}`", "", {}, []

    ranked = result.ranked_payload
    summary = (
        f"**Language:** `{result.preprocessed.language}` · "
        f"**Rank mode:** `{ranked.mode if ranked else '-'}` · "
        f"**Candidates:** `{len(result.raw_results)}` · "
        f"**Model:** `{result.model_used.split('/')[-1]}`"
    )
    answer = f"{note}{result.answer}\n\n{summary}"
    return (
        answer,
        _ranked_markdown(ranked),
        result.preprocessed.model_dump(),
        [item.model_dump() for item in result.raw_results],
    )


with gr.Blocks(title="Bilingual Search Agent") as demo:
    gr.Markdown("# 🔎 Bilingual Search Agent (Arabic & English)")
    gr.Markdown(
        "Preprocessing → DuckDuckGo retrieval → Dense (multilingual-e5-small) / BM25S ranking "
        "→ OpenRouter free LLM"
    )

    with gr.Row():
        with gr.Column(scale=1):
            api_key = gr.Textbox(
                label="OpenRouter API Key",
                type="password",
                value=settings.openrouter_api_key,
                placeholder="sk-or-... (optional)",
            )
            model = gr.Dropdown(label="Free Model", choices=MODELS, value=MODELS[0] if MODELS else None)
            force_mode = gr.Dropdown(label="Ranking Mode", choices=["auto", "dense", "bm25s"], value="auto")
            max_results = gr.Slider(
                label="DDGS Candidates", minimum=5, maximum=15, step=1,
                value=min(max(settings.max_results, 5), 15),
            )
            top_k = gr.Slider(
                label="Ranked Results Kept", minimum=1, maximum=10, step=1,
                value=min(max(settings.top_k, 1), 10),
            )
            do_spell_check = gr.Checkbox(label="Spell Correction", value=True)
            do_analysis = gr.Checkbox(label="NER & WSD (English)", value=True)
            with gr.Accordion("System Prompt", open=False):
                gr.Code(
                    value=build_system_prompt(max_results=settings.max_results, top_k=settings.top_k),
                    language="markdown",
                    interactive=False,
                    label="",
                )

        with gr.Column(scale=3):
            query = gr.Textbox(
                label="Question (English / العربية)",
                lines=2,
                placeholder="e.g. ما هي عاصمة مصر؟  /  how does BM25 ranking work?",
            )
            with gr.Row():
                run_btn = gr.Button("Search", variant="primary", scale=3)
                clear_btn = gr.ClearButton(scale=1)
            answer = gr.Markdown(label="Answer")
            with gr.Tabs():
                with gr.Tab("Ranked Results"):
                    ranked_md = gr.Markdown()
                with gr.Tab("Preprocessing"):
                    prep_json = gr.JSON()
                with gr.Tab("Raw DDGS"):
                    raw_json = gr.JSON()

    outputs = [answer, ranked_md, prep_json, raw_json]
    run_btn.click(
        fn=run_search,
        inputs=[query, api_key, model, force_mode, max_results, top_k, do_spell_check, do_analysis],
        outputs=outputs,
    )
    query.submit(
        fn=run_search,
        inputs=[query, api_key, model, force_mode, max_results, top_k, do_spell_check, do_analysis],
        outputs=outputs,
    )
    clear_btn.add(outputs)

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=int(os.environ.get("PORT", "7860")))
