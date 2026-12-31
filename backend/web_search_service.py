"""
Sanctioned public web & encyclopedic knowledge search service for Lucia.

Supports (zero API key required by default):
  - Optional Tavily API (if TAVILY_API_KEY is configured) for full web results.
  - Optional Serper/Google API (if SERPER_API_KEY is configured) for Google search results.
  - Wikipedia Action Search API + extract snippets (free, public, no key).
  - DuckDuckGo Instant Answer API (free, public, no key).

Includes HTTP keep-alive session and a 5-minute in-memory TTL cache.
"""
import html
import logging
import re
import time
from typing import Any, Dict, List, Tuple

import requests

from backend.config import settings

logger = logging.getLogger("journallab.web_search")

_SESSION = requests.Session()
_SESSION.headers.update({
    "User-Agent": "JournalLab/1.0 (https://journal-lab.vercel.app; academic research assistant)"
})
_CACHE: Dict[Tuple[str, int], Tuple[float, List[Dict[str, str]]]] = {}
_CACHE_TTL = 300.0
_CACHE_MAX = 64


def _clean_html(text: str) -> str:
    return html.unescape(re.sub(r"<[^>]+>", "", text or "")).strip()


def _search_serper(query: str, limit: int) -> List[Dict[str, str]]:
    if not settings.SERPER_API_KEY:
        return []
    resp = _SESSION.post(
        "https://google.serper.dev/search",
        headers={"X-API-KEY": settings.SERPER_API_KEY, "Content-Type": "application/json"},
        json={"q": query, "num": limit},
        timeout=6,
    )
    if resp.status_code != 200:
        return []
    data = resp.json()
    results: List[Dict[str, str]] = []
    ab = data.get("answerBox")
    if isinstance(ab, dict) and (ab.get("answer") or ab.get("snippet")):
        results.append({
            "title": str(ab.get("title") or "Google Answer"),
            "snippet": str(ab.get("answer") or ab.get("snippet"))[:500],
            "url": str(ab.get("link") or "https://www.google.com/search?q=" + requests.utils.quote(query)),
            "provider": "Google",
        })
    for item in (data.get("organic") or [])[:limit]:
        results.append({
            "title": str(item.get("title") or "").strip(),
            "snippet": str(item.get("snippet") or "").strip()[:500],
            "url": str(item.get("link") or "").strip(),
            "provider": "Google",
        })
    return [r for r in results if r["title"] and r["url"]]


def _search_tavily(query: str, limit: int) -> List[Dict[str, str]]:
    if not settings.TAVILY_API_KEY:
        return []
    resp = _SESSION.post(
        "https://api.tavily.com/search",
        json={
            "api_key": settings.TAVILY_API_KEY,
            "query": query,
            "max_results": limit,
            "include_answer": True,
        },
        timeout=6,
    )
    if resp.status_code != 200:
        return []
    data = resp.json()
    results: List[Dict[str, str]] = []
    for item in (data.get("results") or [])[:limit]:
        results.append({
            "title": str(item.get("title") or "").strip(),
            "snippet": str(item.get("content") or "").strip()[:500],
            "url": str(item.get("url") or "").strip(),
            "provider": "Web",
        })
    return [r for r in results if r["title"] and r["url"]]


def _search_wikipedia(query: str, limit: int) -> List[Dict[str, str]]:
    resp = _SESSION.get(
        "https://en.wikipedia.org/w/api.php",
        params={
            "action": "query",
            "list": "search",
            "srsearch": query,
            "format": "json",
            "srlimit": limit,
            "utf8": 1,
        },
        timeout=5,
    )
    if resp.status_code != 200:
        return []
    hits = (resp.json().get("query") or {}).get("search") or []
    results: List[Dict[str, str]] = []
    for h in hits[:limit]:
        title = str(h.get("title") or "").strip()
        snippet = _clean_html(h.get("snippet") or "")
        if not title:
            continue
        url = f"https://en.wikipedia.org/wiki/{requests.utils.quote(title.replace(' ', '_'))}"
        results.append({
            "title": title,
            "snippet": snippet[:500],
            "url": url,
            "provider": "Wikipedia",
        })
    return results


def _search_duckduckgo_instant(query: str, limit: int) -> List[Dict[str, str]]:
    resp = _SESSION.get(
        "https://api.duckduckgo.com/",
        params={"q": query, "format": "json", "no_html": 1, "skip_disambig": 1},
        timeout=4,
    )
    if resp.status_code != 200:
        return []
    data = resp.json()
    results: List[Dict[str, str]] = []
    abstract = str(data.get("AbstractText") or "").strip()
    abstract_url = str(data.get("AbstractURL") or "").strip()
    heading = str(data.get("Heading") or query).strip()
    if abstract and abstract_url:
        results.append({
            "title": heading,
            "snippet": abstract[:500],
            "url": abstract_url,
            "provider": "DuckDuckGo",
        })
    for topic in (data.get("RelatedTopics") or [])[: max(0, limit - len(results))]:
        if isinstance(topic, dict) and topic.get("Text") and topic.get("FirstURL"):
            txt = str(topic["Text"]).strip()
            results.append({
                "title": txt.split(" - ", 1)[0][:80],
                "snippet": txt[:400],
                "url": str(topic["FirstURL"]),
                "provider": "DuckDuckGo",
            })
    return results


def search_web_knowledge(query: str, max_results: int = 4) -> List[Dict[str, str]]:
    """Retrieve concise web & encyclopedic knowledge snippets for Lucia."""
    clean_q = re.sub(r"\s+", " ", str(query or "")).strip()[:180]
    if not clean_q:
        return []

    cache_key = (clean_q.lower(), max_results)
    now = time.monotonic()
    cached = _CACHE.get(cache_key)
    if cached and (now - cached[0]) < _CACHE_TTL:
        return cached[1]

    results: List[Dict[str, str]] = []

    # 1. Optional Google (Serper) / Tavily full web search if key configured
    try:
        results = _search_serper(clean_q, max_results)
    except Exception as exc:
        logger.debug("Serper search skipped: %s", exc)

    if not results:
        try:
            results = _search_tavily(clean_q, max_results)
        except Exception as exc:
            logger.debug("Tavily search skipped: %s", exc)

    # 2. Free public knowledge sources (always available, no key needed)
    if not results:
        try:
            results.extend(_search_duckduckgo_instant(clean_q, 2))
        except Exception as exc:
            logger.debug("DuckDuckGo IA skipped: %s", exc)
        try:
            remaining = max(1, max_results - len(results))
            results.extend(_search_wikipedia(clean_q, remaining))
        except Exception as exc:
            logger.debug("Wikipedia search skipped: %s", exc)

    # Deduplicate by URL
    seen = set()
    unique: List[Dict[str, str]] = []
    for r in results:
        u = r.get("url", "")
        if not u or u in seen:
            continue
        seen.add(u)
        unique.append(r)
        if len(unique) >= max_results:
            break

    if len(_CACHE) >= _CACHE_MAX:
        oldest = min(_CACHE, key=lambda k: _CACHE[k][0])
        _CACHE.pop(oldest, None)
    _CACHE[cache_key] = (now, unique)
    return unique
