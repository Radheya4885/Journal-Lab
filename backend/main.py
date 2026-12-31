import logging
import os
import re
from contextlib import asynccontextmanager
from typing import Any, Dict, Optional

import requests
from fastapi import FastAPI, HTTPException, Query, Response, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse, PlainTextResponse, StreamingResponse
from pydantic import BaseModel

from backend.config import BASE_DIR, settings
from backend.figure_service import figure_service
from backend.openalex_service import search_openalex_papers
from backend.rag_service import rag_service
from backend.retrieval import generate_bibtex, retriever
from backend.schemas import (
    CounterEvidenceRequest,
    CounterEvidenceResponse,
    DomainListResponse,
    ExperimentPlanRequest,
    ExperimentPlanResponse,
    FigureResponse,
    GapAnalysisRequest,
    GapAnalysisResponse,
    HealthResponse,
    LuciaChatRequest,
    LuciaChatResponse,
    LuciaTTSRequest,
    PaperGapExplainRequest,
    PaperGapExplainResponse,
    PaperGapListRequest,
    PaperGapListResponse,
    PaperMetadata,
    RecommendationResponse,
    SearchRequest,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)
logger = logging.getLogger("journallab.api")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifespan context manager to load retrieval indices on startup."""
    logger.info("Initializing %s v%s...", settings.PROJECT_NAME, settings.VERSION)
    try:
        retriever.load_artifacts()
        logger.info("Retriever loaded successfully.")
    except Exception as exc:
        logger.warning(
            "Could not load retriever artifacts at startup: %s. "
            "Search endpoints will return 503 until 'python backend/build_index.py' is executed.",
            exc,
        )
    yield
    logger.info("Shutting down %s...", settings.PROJECT_NAME)


app = FastAPI(
    title=f"{settings.PROJECT_NAME} API",
    version=settings.VERSION,
    description="Production backend API for JournalLab: AI-Based Research Paper Recommendation Platform.",
    lifespan=lifespan,
)

# Enable CORS and GZip compression for faster API responses
app.add_middleware(GZipMiddleware, minimum_size=1024)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _ensure_ready() -> bool:
    """Lazy-load compact retrieval artifacts on demand (essential for serverless cold starts)."""
    if not retriever.is_ready:
        try:
            retriever.load_artifacts()
            logger.info("Retriever artifacts loaded on demand (%s mode).", retriever.artifact_mode)
        except Exception as exc:
            logger.warning("Artifact load attempt failed: %s", exc)
    return retriever.is_ready


@app.api_route("/api/health", methods=["GET", "HEAD"], response_model=HealthResponse, tags=["System"])
def health_check() -> HealthResponse:
    """Report readiness status of the server, dataset, and retrieval indices."""
    is_ready = _ensure_ready()
    paper_count = len(retriever.papers) if retriever.papers is not None else 0

    return HealthResponse(
        status="ready" if is_ready else "initializing_or_artifacts_missing",
        artifacts_ready=is_ready,
        paper_count=paper_count,
        details={
            "embedding_model": settings.EMBEDDING_MODEL_NAME,
            "artifact_mode": retriever.artifact_mode,
            "use_local_encoder": settings.USE_LOCAL_ENCODER,
            "hf_token_configured": bool(settings.HF_TOKEN),
            "rrf_k": settings.RRF_K,
            "groq_configured": bool(settings.GROQ_API_KEY),
            "is_vercel": settings.IS_VERCEL,
            "models_dir": str(settings.MODELS_DIR),
        },
    )


@app.get("/api/domains", response_model=DomainListResponse, tags=["Search"])
def get_supported_domains(response: Response) -> DomainListResponse:
    """Return all supported research domain categories."""
    _ensure_ready()
    response.headers["Cache-Control"] = "public, max-age=3600, s-maxage=86400, stale-while-revalidate=604800"
    return DomainListResponse(domains=retriever.get_supported_domains())


@app.post("/api/recommend", response_model=RecommendationResponse, tags=["Search"])
def recommend_papers(req: SearchRequest) -> RecommendationResponse:
    """
    Search and recommend papers using either:
    - source='local' (default): hybrid TF-IDF + MiniLM RRF over 4,900 indexed arXiv papers
    - source='openalex': live open-access search across 250M+ OpenAlex works
    """
    if req.source and req.source.lower() == "openalex":
        try:
            result = search_openalex_papers(query=req.query, top_k=req.top_k, domain=req.domain)
            return RecommendationResponse(**result)
        except ValueError as val_err:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(val_err))
        except Exception as exc:
            logger.exception("OpenAlex search failed: %s", exc)
            raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=f"OpenAlex search failed: {str(exc)}")

    if not _ensure_ready():
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Retrieval artifacts are not loaded yet. Run 'python backend/build_index.py' to generate model indices.",
        )

    try:
        result = retriever.search(
            query=req.query,
            domain=req.domain,
            top_k=req.top_k,
            rrf_k=settings.RRF_K,
        )
        return RecommendationResponse(**result)
    except ValueError as val_err:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(val_err))
    except Exception as exc:
        logger.exception("Error during paper recommendation: %s", exc)
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=f"Search failed: {str(exc)}")


@app.get("/api/openalex/search", response_model=RecommendationResponse, tags=["Search"])
def openalex_search(
    q: str = Query(..., min_length=1, description="Search query for OpenAlex open-access papers"),
    domain: str = Query(default="Auto"),
    top_k: int = Query(default=10, ge=1, le=25),
) -> RecommendationResponse:
    """Direct GET endpoint for live OpenAlex open-access search."""
    try:
        result = search_openalex_papers(query=q, top_k=top_k, domain=domain)
        return RecommendationResponse(**result)
    except ValueError as val_err:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(val_err))
    except Exception as exc:
        logger.exception("OpenAlex search failed: %s", exc)
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=f"OpenAlex search failed: {str(exc)}")


@app.get("/api/papers/{arxiv_id}", response_model=PaperMetadata, tags=["Papers"])
def get_paper_details(arxiv_id: str) -> PaperMetadata:
    """Fetch metadata for a specific paper by its arXiv ID."""
    if not _ensure_ready():
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Catalog is not loaded yet.",
        )

    paper = retriever.get_paper(arxiv_id)
    if paper is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Paper with arXiv ID '{arxiv_id}' was not found in the local catalog.",
        )
    return paper


@app.get("/api/papers/{arxiv_id}/bibtex", response_class=PlainTextResponse, tags=["Papers"])
def get_paper_bibtex(arxiv_id: str) -> PlainTextResponse:
    """Generate and return clean BibTeX citation format for an arXiv paper."""
    _ensure_ready()
    paper = retriever.get_paper(arxiv_id)
    if paper is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Paper with arXiv ID '{arxiv_id}' was not found.",
        )
    return PlainTextResponse(generate_bibtex(paper), media_type="application/x-bibtex")


@app.post("/api/research-gaps/stream", tags=["AI Research"])
def stream_research_gaps(req: GapAnalysisRequest) -> StreamingResponse:
    """Stream grounded research gap analysis token-by-token."""
    if not _ensure_ready():
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Retrieval engine is not ready.",
        )
    return StreamingResponse(
        rag_service.stream_find_research_gaps(topic=req.topic, domain=req.domain, top_k=req.top_k),
        media_type="text/plain",
    )


@app.post("/api/research-gaps", response_model=GapAnalysisResponse, tags=["AI Research"])
def analyze_research_gaps(req: GapAnalysisRequest) -> GapAnalysisResponse:
    """Perform grounded research gap analysis using top retrieved papers and Groq RAG."""
    if not _ensure_ready():
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Retrieval engine is not ready.",
        )

    try:
        return rag_service.find_research_gaps(topic=req.topic, domain=req.domain, top_k=req.top_k)
    except ValueError as val_err:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(val_err))
    except Exception as exc:
        logger.exception("Gap analysis error: %s", exc)
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(exc))


@app.post("/api/counter-evidence", response_model=CounterEvidenceResponse, tags=["AI Research"])
def test_counter_evidence(req: CounterEvidenceRequest) -> CounterEvidenceResponse:
    """Stress-test a proposed research gap against potential counter-evidence and overlapping prior art."""
    if not _ensure_ready():
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Retrieval engine is not ready.",
        )

    try:
        return rag_service.stress_test_research_gap(
            research_topic=req.topic,
            candidate_gap=req.candidate_gap,
            domain=req.domain,
            papers_per_search=req.papers_per_search,
        )
    except ValueError as val_err:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(val_err))
    except Exception as exc:
        logger.exception("Counter-evidence test error: %s", exc)
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(exc))


@app.post("/api/plan-experiment/stream", tags=["AI Research"])
def stream_plan_experiment(req: ExperimentPlanRequest) -> StreamingResponse:
    """Stream 10-section experiment plan token-by-token."""
    if not _ensure_ready():
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Retrieval engine is not ready.",
        )
    return StreamingResponse(
        rag_service.stream_plan_research_experiment(
            research_topic=req.research_topic,
            candidate_gap=req.candidate_gap,
            domain=req.domain,
            top_k=req.top_k,
        ),
        media_type="text/plain",
    )


@app.post("/api/plan-experiment", response_model=ExperimentPlanResponse, tags=["AI Research"])
def plan_experiment(req: ExperimentPlanRequest) -> ExperimentPlanResponse:
    """Generate a reproducible, 10-section experimental research plan for a candidate gap."""
    if not _ensure_ready():
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Retrieval engine is not ready.",
        )

    try:
        return rag_service.plan_research_experiment(
            research_topic=req.research_topic,
            candidate_gap=req.candidate_gap,
            domain=req.domain,
            top_k=req.top_k,
        )
    except ValueError as val_err:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(val_err))
    except Exception as exc:
        logger.exception("Experiment planning error: %s", exc)
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(exc))


@app.get("/api/papers/{arxiv_id}/figures", response_model=FigureResponse, tags=["Multimodal"])
def get_paper_figure(
    arxiv_id: str,
    response: Response,
    title: Optional[str] = Query(default=None),
    abstract: Optional[str] = Query(default=None),
) -> FigureResponse:
    """Extract or retrieve the architecture/framework figure for a paper."""
    fig = figure_service.get_paper_figure(arxiv_id, title=title or "", abstract=abstract or "")
    if fig is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Could not extract a diagram or preview page for paper {arxiv_id}.",
        )
    # Cache real figures at Vercel Edge CDN for 24h so repeat loads take ~50ms
    if "generated schematic" not in (fig.fetch_mode or "").lower():
        response.headers["Cache-Control"] = "public, max-age=3600, s-maxage=86400, stale-while-revalidate=604800"
    return fig


class FigureExplainRequest(BaseModel):
    title: str
    abstract: str

@app.post("/api/papers/{arxiv_id}/figures/explain", tags=["Multimodal"])
def explain_paper_figure(arxiv_id: str, req: FigureExplainRequest) -> Dict[str, str]:
    """Provide a multimodal vision explanation for the paper's extracted figure."""
    explanation = figure_service.explain_figure(arxiv_id, req.title, req.abstract)
    return {"arxiv_id": arxiv_id, "explanation": explanation}


@app.post("/api/papers/{arxiv_id}/research-gaps", response_model=PaperGapListResponse, tags=["AI Research"])
def get_paper_research_gaps(arxiv_id: str, req: PaperGapListRequest) -> PaperGapListResponse:
    """Extract a clickable list of specific research gaps for a single paper (Groq with preview fallback)."""
    _ensure_ready()
    title = req.title or ""
    abstract = req.abstract or ""
    domain_tags = req.domain_tags or []
    if (not title or not abstract) and retriever.is_ready:
        paper = retriever.get_paper(arxiv_id)
        if paper is not None:
            title = title or paper.title
            abstract = abstract or paper.abstract
            domain_tags = domain_tags or paper.domain_tags
    if not title and not abstract:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Paper '{arxiv_id}' was not found and no title/abstract was supplied.",
        )
    return rag_service.extract_paper_gaps(
        arxiv_id=arxiv_id,
        title=title,
        abstract=abstract,
        domain_tags=domain_tags,
    )


@app.post("/api/papers/{arxiv_id}/research-gaps/explain", response_model=PaperGapExplainResponse, tags=["AI Research"])
def explain_paper_research_gap(arxiv_id: str, req: PaperGapExplainRequest) -> PaperGapExplainResponse:
    """Use Groq AI to explain a selected research gap from a specific paper."""
    _ensure_ready()
    title = req.title or ""
    abstract = req.abstract or ""
    domain_tags = req.domain_tags or []
    if (not title or not abstract) and retriever.is_ready:
        paper = retriever.get_paper(arxiv_id)
        if paper is not None:
            title = title or paper.title
            abstract = abstract or paper.abstract
            domain_tags = domain_tags or paper.domain_tags
    try:
        return rag_service.explain_paper_gap(
            arxiv_id=arxiv_id,
            title=title,
            abstract=abstract,
            gap_title=req.gap_title,
            gap_summary=req.gap_summary,
            domain_tags=domain_tags,
        )
    except ValueError as val_err:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(val_err))
    except Exception as exc:
        logger.exception("Paper gap explanation error for %s: %s", arxiv_id, exc)
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(exc))


@app.post("/api/lucia/chat", response_model=LuciaChatResponse, tags=["AI Research"])
def lucia_chat(req: LuciaChatRequest) -> LuciaChatResponse:
    """Multi-turn research paper chat assistant (Lucia) powered by Groq + hybrid retrieval."""
    _ensure_ready()
    try:
        return rag_service.chat_with_lucia(
            messages=req.messages,
            paper_context=req.paper_context,
            extra_papers=req.extra_papers,
            use_openalex=req.use_openalex,
            use_web_search=req.use_web_search,
        )
    except ValueError as val_err:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(val_err))
    except Exception as exc:
        logger.exception("Lucia chat error: %s", exc)
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(exc))


def _strip_markdown_for_speech(text: str, max_chars: int = 1100) -> str:
    """Clean Markdown, citations, and URLs so Lucia reads naturally aloud."""
    t = re.sub(r"```[\s\S]*?```", " ", text)
    t = re.sub(r"\[?(?:arXiv|OpenAlex):\s*[A-Za-z0-9.]+\]?", "", t, flags=re.IGNORECASE)
    t = re.sub(r"https?://\S+", "", t)
    t = re.sub(r"^#{1,6}\s+", "", t, flags=re.MULTILINE)
    t = re.sub(r"[\*_`>~]", "", t)
    t = re.sub(r"\s+", " ", t).strip()
    if len(t) > max_chars:
        cut = t[:max_chars].rsplit(".", 1)[0].strip()
        t = (cut + ".") if len(cut) > 80 else t[:max_chars].rsplit(" ", 1)[0] + "..."
    return t


@app.post("/api/lucia/tts", tags=["AI Research"])
def lucia_tts(req: LuciaTTSRequest) -> Response:
    """Synthesize Lucia's spoken reply as MP3 audio via ElevenLabs."""
    api_key = settings.ELEVENLABS_API_KEY or os.environ.get("ELEVENLABS_API_KEY", "")
    if not api_key:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="ELEVENLABS_API_KEY is not configured on the server.",
        )

    spoken_text = _strip_markdown_for_speech(req.text)
    if not spoken_text:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="No speakable text provided.")

    voice_id = (req.voice_id or settings.ELEVENLABS_VOICE_ID or "EXAVITQu4vr4xnSDxMaL").strip()
    url = f"https://api.elevenlabs.io/v1/text-to-speech/{voice_id}"
    payload = {
        "text": spoken_text,
        "model_id": settings.ELEVENLABS_MODEL_ID or "eleven_flash_v2_5",
        "voice_settings": {
            "stability": 0.45,
            "similarity_boost": 0.78,
        },
    }
    try:
        resp = requests.post(
            url,
            headers={
                "xi-api-key": api_key,
                "Accept": "audio/mpeg",
                "Content-Type": "application/json",
            },
            json=payload,
            timeout=20,
        )
        if resp.status_code != 200:
            err_msg = f"ElevenLabs returned HTTP {resp.status_code}"
            try:
                detail = resp.json().get("detail", {})
                if isinstance(detail, dict) and detail.get("message"):
                    err_msg = detail["message"]
            except Exception:
                pass
            raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=err_msg)
        return Response(
            content=resp.content,
            media_type="audio/mpeg",
            headers={"X-TTS-Provider": "elevenlabs"},
        )
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("ElevenLabs TTS error: %s", exc)
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=f"TTS failed: {exc}")


# --- Frontend Direct Delivery Routes ---
@app.api_route("/", methods=["GET", "HEAD"], response_class=FileResponse, include_in_schema=False)
def serve_index() -> FileResponse:
    """Serve the JournalLab frontend application directly from FastAPI."""
    return FileResponse(settings.BASE_DIR / "index.html")


@app.get("/styles.css", response_class=FileResponse, include_in_schema=False)
def serve_styles() -> FileResponse:
    """Serve frontend CSS styling."""
    return FileResponse(settings.BASE_DIR / "styles.css")


@app.get("/app.js", response_class=FileResponse, include_in_schema=False)
def serve_app_js() -> FileResponse:
    """Serve frontend client interaction logic."""
    return FileResponse(settings.BASE_DIR / "app.js")


@app.get("/gradient-wave-bg.js", response_class=FileResponse, include_in_schema=False)
def serve_gradient_wave_js() -> FileResponse:
    """Serve WebGL gradient wave background animation script."""
    return FileResponse(settings.BASE_DIR / "gradient-wave-bg.js")


