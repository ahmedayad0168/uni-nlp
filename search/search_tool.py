""" search_tool.py
        Web search tool using ddgs (Dux Distributed Global Search).
        Returns up to 10 normalized SearchResult items formatted directly for matching.py and LLM agents.
"""

from ddgs import DDGS
from ddgs.exceptions import DDGSException, RatelimitException, TimeoutException

from schemas import SearchResult, get_settings


def ddgs_search( query: str, *, max_results: int = 10, region: str = "us-en", safesearch: str = "moderate", 
                     timelimit: str | None = None, backend: str = "auto", timeout: int | None = None) -> list[SearchResult]:
    """
    Search the web with DDGS and return up to `max_results` (default 10) results.

    Returns a list of SearchResult (title, text, url). `timeout` defaults to
    Settings.search_timeout_seconds.
    """
    cleaned_query = " ".join((query or "").split())
    if not cleaned_query:
        return []

    request_timeout = timeout if timeout is not None else get_settings().search_timeout_seconds

    try:
        raw_results = DDGS(timeout=request_timeout).text(cleaned_query, region= region, safesearch= safesearch, 
                                                 timelimit= timelimit, max_results= max_results, backend= backend)
    except (RatelimitException, TimeoutException, DDGSException) as exc:
        print(f"[search_tool] DDGS search failed for {cleaned_query!r}: {exc}")
        return []

    normalized: list[SearchResult] = []
    for item in raw_results or []:
        result = SearchResult(
            title=item.get("title") or "",
            text=item.get("body") or "",
            url=item.get("href") or "",
        )
        if result.title or result.text:
            normalized.append(result)

    return normalized
