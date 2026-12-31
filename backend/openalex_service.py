import logging
import time
from typing import Any, Dict, List, Optional, Tuple

import requests

from backend.config import settings
from backend.schemas import PaperMetadata

logger = logging.getLogger("journallab.openalex")

OPENALEX_API_URL = "https://api.openalex.org/works"
OPENALEX_SELECT = (
    "id,doi,display_name,title,publication_year,cited_by_count,"
    "open_access,primary_location,best_oa_location,authorships,"
    "abstract_inverted_index,topics,ids,relevance_score"
)

# Reuse TCP/TLS connections across warm requests + short in-memory TTL cache
_OA_SESSION = requests.Session()
_OA_SESSION.headers.update({
    "User-Agent": "JournalLab/1.0 (https://journal-lab.vercel.app; mailto:journallab@users.noreply.github.com)"
})
_OA_CACHE: Dict[Tuple[str, int, str], Tuple[float, Dict[str, Any]]] = {}
_OA_CACHE_TTL = 300.0  # 5 minutes
_OA_CACHE_MAX = 64


def decode_inverted_abstract(inverted_index: Optional[Dict[str, List[int]]]) -> str:
    """Reconstruct readable abstract text from OpenAlex abstract_inverted_index."""
    if not inverted_index or not isinstance(inverted_index, dict):
        return ""
    max_pos = -1
    for positions in inverted_index.values():
        if positions:
            top = max(positions)
            if top > max_pos:
                max_pos = top
    if max_pos < 0 or max_pos > 1500:
        return ""
    words = [""] * (max_pos + 1)
    for word, positions in inverted_index.items():
        for pos in positions:
            if 0 <= pos <= max_pos:
                words[pos] = word
    return " ".join(w for w in words if w).strip()


def _extract_arxiv_id(ids_obj: Dict[str, Any]) -> Optional[str]:
    raw = (ids_obj or {}).get("arxiv")
    if not raw:
        return None
    text = str(raw).strip()
    for prefix in ("https://arxiv.org/abs/", "http://arxiv.org/abs/", "https://arxiv.org/pdf/", "arxiv:"):
        if text.lower().startswith(prefix):
            text = text[len(prefix):]
    text = text.replace(".pdf", "").strip()
    return text or None


def _normalize_work(work: Dict[str, Any], rank: int) -> PaperMetadata:
    raw_id = str(work.get("id") or "").replace("https://openalex.org/", "").strip()
    ids_obj = work.get("ids") or {}
    arxiv_id = _extract_arxiv_id(ids_obj)
    paper_id = arxiv_id or raw_id or f"oa_{rank}"

    title = str(work.get("display_name") or work.get("title") or "Untitled Paper").strip()
    abstract = decode_inverted_abstract(work.get("abstract_inverted_index"))
    if not abstract:
        abstract = "Abstract not provided by OpenAlex for this open-access record. Open the paper or PDF link to read the full text."

    authorships = work.get("authorships") or []
    author_names = [
        str((a.get("author") or {}).get("display_name") or "").strip()
        for a in authorships[:8]
    ]
    author_names = [n for n in author_names if n]
    if len(authorships) > 8 and author_names:
        authors_str = ", ".join(author_names) + f" (+{len(authorships) - 8} more)"
    else:
        authors_str = ", ".join(author_names) if author_names else "Unknown Authors"

    primary_loc = work.get("primary_location") or {}
    best_oa = work.get("best_oa_location") or {}
    oa_info = work.get("open_access") or {}

    source_obj = primary_loc.get("source") or best_oa.get("source") or {}
    venue = str(source_obj.get("display_name") or "").strip() or None

    doi_raw = work.get("doi")
    doi = str(doi_raw).replace("https://doi.org/", "").strip() if doi_raw else None

    landing_url = (
        primary_loc.get("landing_page_url")
        or best_oa.get("landing_page_url")
        or (f"https://arxiv.org/abs/{arxiv_id}" if arxiv_id else None)
        or (f"https://doi.org/{doi}" if doi else None)
        or f"https://openalex.org/{raw_id}"
    )
    pdf_url = (
        best_oa.get("pdf_url")
        or primary_loc.get("pdf_url")
        or oa_info.get("oa_url")
        or (f"https://arxiv.org/pdf/{arxiv_id}.pdf" if arxiv_id else None)
    )

    topics = work.get("topics") or []
    domain_tags: List[str] = []
    for t in topics[:3]:
        field_name = ((t.get("field") or {}).get("display_name") or "").strip()
        topic_name = (t.get("display_name") or "").strip()
        label = field_name or topic_name
        if label and label not in domain_tags:
            domain_tags.append(label)
    if not domain_tags:
        domain_tags = ["Open Access"]

    pub_year = work.get("publication_year")
    try:
        pub_year = int(pub_year) if pub_year is not None else None
    except (TypeError, ValueError):
        pub_year = None

    cites = work.get("cited_by_count")
    try:
        cites = int(cites) if cites is not None else 0
    except (TypeError, ValueError):
        cites = 0

    rel_score = work.get("relevance_score")
    try:
        rel_score = round(float(rel_score), 4) if rel_score is not None else None
    except (TypeError, ValueError):
        rel_score = None

    return PaperMetadata(
        arxiv_id=paper_id,
        title=title,
        abstract=abstract,
        authors=authors_str,
        publication_year=pub_year,
        doi=doi,
        url=str(landing_url),
        pdf_url=str(pdf_url) if pdf_url else None,
        citation_count=cites,
        venue=venue,
        domain_tags=domain_tags,
        rank=rank,
        rrf_score=rel_score,
        source="openalex",
        openalex_id=raw_id or None,
        oa_status=str(oa_info.get("oa_status") or "open").lower(),
        has_arxiv=bool(arxiv_id),
    )


def search_openalex_papers(query: str, top_k: int = 10, domain: str = "Auto") -> Dict[str, Any]:
    """Query OpenAlex live API for open-access research papers across all disciplines."""
    clean_query = str(query or "").strip()
    if not clean_query:
        raise ValueError("Query cannot be empty.")

    clamped_k = max(1, min(int(top_k), 25))
    cache_key = (clean_query.lower(), clamped_k, domain)
    now = time.monotonic()
    cached = _OA_CACHE.get(cache_key)
    if cached and (now - cached[0]) < _OA_CACHE_TTL:
        return cached[1]

    search_terms = clean_query
    if domain and domain not in ("Auto", "All domains", "Other / Interdisciplinary"):
        search_terms = f"{clean_query} {domain}"

    params: Dict[str, Any] = {
        "search": search_terms,
        "per-page": clamped_k,
        "filter": "open_access.is_oa:true",
        "select": OPENALEX_SELECT,
    }
    if settings.OPENALEX_API_KEY:
        params["api_key"] = settings.OPENALEX_API_KEY

    resp = _OA_SESSION.get(OPENALEX_API_URL, params=params, timeout=10)
    if resp.status_code == 429:
        raise RuntimeError("OpenAlex daily free rate limit reached. Try again later or configure OPENALEX_API_KEY.")
    if resp.status_code != 200:
        raise RuntimeError(f"OpenAlex API returned HTTP {resp.status_code}.")

    payload = resp.json()
    works = payload.get("results") or []
    results = [_normalize_work(w, rank=i + 1) for i, w in enumerate(works)]
    total_available = int((payload.get("meta") or {}).get("count") or len(results))

    response_obj = {
        "query": clean_query,
        "domain": domain,
        "is_arxiv_id_query": False,
        "seed_paper": None,
        "total_results": len(results),
        "results": results,
        "retrieval_mode": "openalex_live_oa",
        "source": "openalex",
        "total_available": total_available,
    }
    if len(_OA_CACHE) >= _OA_CACHE_MAX:
        oldest_key = min(_OA_CACHE, key=lambda k: _OA_CACHE[k][0])
        _OA_CACHE.pop(oldest_key, None)
    _OA_CACHE[cache_key] = (now, response_obj)
    return response_obj
