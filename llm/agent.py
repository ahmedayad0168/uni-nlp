"""
llm/agent.py
Orchestrates preprocessing -> DDGS search -> dense/BM25S ranking -> OpenRouter LLM synthesis.
Supports native OpenRouter tool calling with a deterministic pipeline fallback.
"""

import json
from typing import Any

from llm.provider import OpenRouterProvider
from llm.system_prompt import build_system_prompt
from schemas import AgentResponse, PreprocessResult, RankMode, RankedPayload, SearchResult, get_settings
from search.search_tool import ddgs_search
from text.matching import match_and_rank_tool
from text.preprocess_text import preprocess_text


TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "ddgs_search",
            "description": "Search DuckDuckGo and return up to 10 normalized results (title, text, url).",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Search query."},
                    "max_results": {"type": "integer", "default": 10},
                    "region": {"type": "string", "default": "us-en"},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "match_and_rank",
            "description": "Rank candidate results using dense embeddings (understanding) or bm25s (exact/nearby words).",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "top_k": {"type": "integer", "default": 5},
                    "force_mode": {
                        "type": "string",
                        "enum": ["dense", "bm25s"],
                        "nullable": True,
                    },
                },
                "required": ["query"],
            },
        },
    },
]


class BilingualSearchAgent:
    """Agent combining preprocessing, DDGS retrieval, hybrid ranking, and OpenRouter LLM."""

    def __init__(
        self,
        provider: OpenRouterProvider | None = None,
        *,
        max_results: int | None = None,
        top_k: int | None = None,
        max_tool_steps: int | None = None,
    ) -> None:
        settings = get_settings()
        self.provider = provider
        self.max_results = settings.max_results if max_results is None else max_results
        self.top_k = settings.top_k if top_k is None else top_k
        self.max_tool_steps = settings.max_tool_steps if max_tool_steps is None else max_tool_steps
        self.system_prompt = build_system_prompt(
            max_results=self.max_results,
            top_k=self.top_k,
        )

    def _default_region(self, lang: str) -> str:
        return "xa-ar" if lang == "ar" else "us-en"

    def _deterministic_retrieve_and_rank(
        self,
        query: str,
        preprocessed: PreprocessResult,
        *,
        force_mode: RankMode | None = None,
    ) -> tuple[list[SearchResult], RankedPayload]:
        search_query = preprocessed.corrected_text or query
        region = self._default_region(preprocessed.language)
        raw_results = ddgs_search(
            search_query,
            max_results=self.max_results,
            region=region,
        )
        ranked = match_and_rank_tool(
            query=query,
            llm_results=raw_results,
            preprocessed=preprocessed,
            top_k=self.top_k,
            force_mode=force_mode,
        )
        return raw_results, ranked

    @staticmethod
    def _format_evidence(ranked: RankedPayload) -> str:
        if not ranked.results:
            return "No web results were retrieved."
        blocks = [
            f"[{item.rank}] {item.title} "
            f"(mode={item.rank_mode}, score={item.score:.4f})\n"
            f"URL: {item.url}\n"
            f"Snippet: {item.text}"
            for item in ranked.results
        ]
        return "\n\n".join(blocks)

    def run(
        self,
        user_query: str,
        *,
        force_mode: RankMode | None = None,
        do_spell_check: bool = True,
        do_analysis: bool = True,
        chat_history: list[dict[str, str]] | None = None,
    ) -> AgentResponse:
        pre = preprocess_text(
            user_query,
            do_spell_check=do_spell_check,
            do_analysis=do_analysis,
        )
        raw_results: list[SearchResult] = []
        ranked_payload: RankedPayload | None = None
        tool_trace: list[dict[str, Any]] = []

        # If no OpenRouter provider is configured, still run retrieval + ranking cleanly
        if self.provider is None:
            raw_results, ranked_payload = self._deterministic_retrieve_and_rank(
                user_query, pre, force_mode=force_mode
            )
            evidence = self._format_evidence(ranked_payload)
            return AgentResponse(
                query=user_query,
                answer=f"LLM provider not configured. Top ranked evidence:\n\n{evidence}",
                model_used="none (ranking-only)",
                preprocessed=pre,
                raw_results=raw_results,
                ranked_payload=ranked_payload,
                tool_trace=tool_trace,
            )

        messages: list[dict[str, Any]] = [{"role": "system", "content": self.system_prompt}]
        if chat_history:
            messages.extend(chat_history[-6:])

        user_payload = (
            f"User Query: {user_query}\n"
            f"Preprocessed Metadata:\n{json.dumps(pre.model_dump(), ensure_ascii=False)}"
        )
        messages.append({"role": "user", "content": user_payload})

        model_used = self.provider.model

        try:
            for _ in range(self.max_tool_steps):
                response, model_used = self.provider.chat(
                    messages,
                    tools=TOOL_SCHEMAS,
                    tool_choice="auto",
                    temperature=0.2,
                )
                msg = response.choices[0].message
                tool_calls = getattr(msg, "tool_calls", None) or []

                if not tool_calls:
                    final_text = (msg.content or "").strip()
                    if ranked_payload is None:
                        raw_results, ranked_payload = self._deterministic_retrieve_and_rank(
                            user_query, pre, force_mode=force_mode
                        )
                    return AgentResponse(
                        query=user_query,
                        answer=final_text or self._format_evidence(ranked_payload),
                        model_used=model_used,
                        preprocessed=pre,
                        raw_results=raw_results,
                        ranked_payload=ranked_payload,
                        tool_trace=tool_trace,
                    )

                messages.append(
                    {
                        "role": "assistant",
                        "content": msg.content or "",
                        "tool_calls": [
                            {
                                "id": tc.id,
                                "type": "function",
                                "function": {
                                    "name": tc.function.name,
                                    "arguments": tc.function.arguments,
                                },
                            }
                            for tc in tool_calls
                        ],
                    }
                )

                for tc in tool_calls:
                    name = tc.function.name
                    args = json.loads(tc.function.arguments or "{}")

                    if name == "ddgs_search":
                        q = args.get("query") or pre.corrected_text or user_query
                        region = args.get("region") or self._default_region(pre.language)
                        max_res = int(args.get("max_results") or self.max_results)
                        raw_results = ddgs_search(q, max_results=max_res, region=region)
                        tool_trace.append({"tool": name, "args": args, "count": len(raw_results)})
                        tool_output = json.dumps(
                            [result.model_dump() for result in raw_results], ensure_ascii=False
                        )
                    elif name == "match_and_rank":
                        if not raw_results:
                            raw_results = ddgs_search(
                                pre.corrected_text or user_query,
                                max_results=self.max_results,
                                region=self._default_region(pre.language),
                            )
                        ranked_payload = match_and_rank_tool(
                            query=args.get("query") or user_query,
                            llm_results=raw_results,
                            preprocessed=pre,
                            top_k=int(args.get("top_k") or self.top_k),
                            force_mode=args.get("force_mode") or force_mode,
                        )
                        tool_trace.append(
                            {
                                "tool": name,
                                "mode": ranked_payload.mode,
                                "reason": ranked_payload.reason,
                                "count": len(ranked_payload.results),
                            }
                        )
                        tool_output = json.dumps(ranked_payload.model_dump(), ensure_ascii=False)
                    else:
                        tool_output = json.dumps({"error": f"Unknown tool: {name}"})

                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc.id,
                            "content": tool_output,
                        }
                    )

        except Exception:
            # Graceful fallback if a free model does not support tool calling reliably
            raw_results, ranked_payload = self._deterministic_retrieve_and_rank(
                user_query, pre, force_mode=force_mode
            )
            evidence = self._format_evidence(ranked_payload)
            synth_messages = [
                {"role": "system", "content": self.system_prompt},
                {
                    "role": "user",
                    "content": (
                        f"Query: {user_query}\n"
                        f"Language: {pre.language}\n"
                        f"Ranked Evidence:\n{evidence}\n\n"
                        "Write a concise, grounded answer with [1], [2] citations."
                    ),
                },
            ]
            response, model_used = self.provider.chat(synth_messages, temperature=0.2)
            answer = (response.choices[0].message.content or "").strip() or evidence
            tool_trace.append({"tool": "fallback_pipeline", "mode": ranked_payload.mode})
            return AgentResponse(
                query=user_query,
                answer=answer,
                model_used=model_used,
                preprocessed=pre,
                raw_results=raw_results,
                ranked_payload=ranked_payload,
                tool_trace=tool_trace,
            )

        if ranked_payload is None:
            raw_results, ranked_payload = self._deterministic_retrieve_and_rank(
                user_query, pre, force_mode=force_mode
            )
        return AgentResponse(
            query=user_query,
            answer=self._format_evidence(ranked_payload),
            model_used=model_used,
            preprocessed=pre,
            raw_results=raw_results,
            ranked_payload=ranked_payload,
            tool_trace=tool_trace,
        )
