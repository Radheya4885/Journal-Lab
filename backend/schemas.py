from typing import Any, Optional
from pydantic import BaseModel, Field

class HealthResponse(BaseModel):
    status: str
    artifacts_ready: bool
    paper_count: int = 0
    details: dict[str, Any] = Field(default_factory=dict)

class DomainListResponse(BaseModel):
    domains: list[str]

class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1, description="Research query or arXiv ID/URL")
    domain: str = Field(default="Auto", description="Domain name, e.g. 'Machine Learning' or 'Auto'")
    top_k: int = Field(default=10, ge=1, le=50, description="Number of recommendations to return")
    source: str = Field(default="local", description="Search source: 'local' (4,900 arXiv hybrid) or 'openalex' (live 250M+ open-access)")

class PaperMetadata(BaseModel):
    arxiv_id: str
    title: str
    abstract: str
    authors: Optional[str] = None
    categories: Optional[str] = None
    primary_category: Optional[str] = None
    publication_year: Optional[int] = None
    doi: Optional[str] = None
    url: Optional[str] = None
    pdf_url: Optional[str] = None
    citation_count: Optional[int] = None
    venue: Optional[str] = None
    domain_tags: list[str] = Field(default_factory=list)
    rank: Optional[int] = None
    rrf_score: Optional[float] = None
    tfidf_score: Optional[float] = None
    semantic_score: Optional[float] = None
    source: str = "arxiv_local"
    openalex_id: Optional[str] = None
    oa_status: Optional[str] = None
    has_arxiv: bool = True

class RecommendationResponse(BaseModel):
    query: str
    domain: str
    is_arxiv_id_query: bool = False
    seed_paper: Optional[PaperMetadata] = None
    total_results: int
    results: list[PaperMetadata]
    retrieval_mode: Optional[str] = None
    source: str = "local"
    total_available: Optional[int] = None

class GapAnalysisRequest(BaseModel):
    topic: str = Field(..., min_length=1)
    domain: str = Field(default="Auto")
    top_k: int = Field(default=15, ge=5, le=30)

class GapAnalysisResponse(BaseModel):
    topic: str
    domain: str
    report: str
    retrieved_papers_count: int
    cited_paper_ids: list[str] = Field(default_factory=list)
    unsupported_citation_ids: list[str] = Field(default_factory=list)
    disclaimer: str

class CounterEvidenceRequest(BaseModel):
    topic: str = Field(..., min_length=1)
    candidate_gap: str = Field(..., min_length=1)
    domain: str = Field(default="Auto")
    papers_per_search: int = Field(default=10, ge=3, le=20)

class CounterEvidenceResponse(BaseModel):
    topic: str
    candidate_gap: str
    report: str
    unique_papers_examined: int
    unmatched_ids: list[str] = Field(default_factory=list)

class ExperimentPlanRequest(BaseModel):
    research_topic: str = Field(..., min_length=1)
    candidate_gap: str = Field(..., min_length=1)
    domain: str = Field(default="Auto")
    top_k: int = Field(default=10, ge=3, le=20)

class ExperimentPlanResponse(BaseModel):
    research_topic: str
    candidate_gap: str
    plan: str
    supporting_papers_count: int
    unmatched_ids: list[str] = Field(default_factory=list)

class FigureResponse(BaseModel):
    arxiv_id: str
    caption: str
    image_data_uri: Optional[str] = None
    fetch_mode: str
    paper_url: str
    explanation: Optional[str] = None


class PaperGapItem(BaseModel):
    id: int
    title: str
    category: str = "Open Challenge"
    short_summary: str


class PaperGapListRequest(BaseModel):
    title: Optional[str] = None
    abstract: Optional[str] = None
    domain_tags: list[str] = Field(default_factory=list)


class PaperGapListResponse(BaseModel):
    arxiv_id: str
    title: str
    gaps: list[PaperGapItem]
    source: str  # "groq" or "fallback"
    model: Optional[str] = None
    warning: Optional[str] = None


class PaperGapExplainRequest(BaseModel):
    title: Optional[str] = None
    abstract: Optional[str] = None
    domain_tags: list[str] = Field(default_factory=list)
    gap_title: str = Field(..., min_length=1)
    gap_summary: str = Field(default="")


class PaperGapExplainResponse(BaseModel):
    arxiv_id: str
    gap_title: str
    explanation: str
    source: str = "groq"
    model: str
    cited_paper_ids: list[str] = Field(default_factory=list)


class LuciaMessage(BaseModel):
    role: str = Field(..., pattern="^(user|assistant)$")
    content: str = Field(..., min_length=1, max_length=4000)


class LuciaPaperContext(BaseModel):
    arxiv_id: str
    title: str
    abstract: str = ""
    authors: Optional[str] = None
    publication_year: Optional[int] = None
    venue: Optional[str] = None
    citation_count: Optional[int] = None
    doi: Optional[str] = None
    url: Optional[str] = None
    domain_tags: list[str] = Field(default_factory=list)
    source: str = "local"


class LuciaChatRequest(BaseModel):
    messages: list[LuciaMessage] = Field(..., min_length=1, max_length=32)
    paper_context: Optional[LuciaPaperContext] = None
    extra_papers: list[LuciaPaperContext] = Field(default_factory=list)
    use_openalex: bool = False
    use_web_search: bool = True


class LuciaSourceChip(BaseModel):
    id: str
    label: str
    title: str
    url: str
    kind: str = "paper"  # "paper" | "web"


class LuciaChatResponse(BaseModel):
    reply: str
    model: str
    cited_paper_ids: list[str] = Field(default_factory=list)
    context_papers: list[LuciaSourceChip] = Field(default_factory=list)
    web_results_count: int = 0


class LuciaTTSRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=3000)
    voice_id: Optional[str] = None
