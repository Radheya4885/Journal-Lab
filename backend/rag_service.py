import json
import logging
import os
import re
from typing import Any, Dict, List, Optional, Set

from backend.config import settings
from backend.retrieval import retriever
from backend.schemas import (
    CounterEvidenceResponse,
    ExperimentPlanResponse,
    GapAnalysisResponse,
    LuciaChatResponse,
    LuciaMessage,
    LuciaPaperContext,
    LuciaSourceChip,
    PaperGapExplainResponse,
    PaperGapItem,
    PaperGapListResponse,
)

logger = logging.getLogger("journallab.rag")

class GroqRAGService:
    """Evidence-grounded RAG service for gap analysis, counter-evidence testing, and experiment planning."""

    def __init__(self) -> None:
        self._client = None

    def get_client(self):
        """Lazy load Groq client when API key is available."""
        api_key = settings.GROQ_API_KEY or os.environ.get("GROQ_API_KEY", "")
        if not api_key:
            raise ValueError(
                "GROQ_API_KEY is not configured. Set GROQ_API_KEY in your .env file or environment variables "
                "to enable AI gap analysis, counter-evidence verification, and experiment planning."
            )
        if self._client is None:
            try:
                from groq import Groq
                self._client = Groq(api_key=api_key)
            except Exception as e:
                raise RuntimeError(f"Failed to initialize Groq client: {e}")
        return self._client

    def find_research_gaps(self, topic: str, domain: str = "Auto", top_k: int = 15) -> GapAnalysisResponse:
        """Analyze top retrieved papers to discover grounded research gaps."""
        client = self.get_client()

        search_result = retriever.search(topic, domain=domain, top_k=top_k)
        papers = search_result["results"]

        if not papers:
            raise ValueError(f"No papers were retrieved for topic: '{topic}' in domain: '{domain}'.")

        evidence_blocks = []
        for p in papers:
            evidence_blocks.append(
                f"[arXiv:{p.arxiv_id}]\n"
                f"Title: {p.title}\n"
                f"Domains: {', '.join(p.domain_tags)}\n"
                f"Abstract: {p.abstract}"
            )
        evidence = "\n\n".join(evidence_blocks)

        prompt = f"""
You are JournalLab's Research Gap Analysis Assistant.

RESEARCH TOPIC:
{topic}

RETRIEVED PAPERS:
<evidence>
{evidence}
</evidence>

Analyze the supplied papers and produce these sections:

1. RESEARCH LANDSCAPE & CORE CONTRIBUTIONS
Summarize the main themes, approaches, and findings represented in the evidence.

2. RESEARCH GAPS & OPEN CHALLENGES (EXPLAINED IN VERY SIMPLE AND UNDERSTANDABLE TERMS)
Identify 3-4 promising, evidence-grounded research gap hypotheses directly stemming from this research.
Explain each research gap in very simple, plain, easy-to-understand terms:
- What is missing or unsolved (in 1 simple, plain sentence)
- Why this matters to researchers and practitioners
- Supporting evidence: Exact arXiv IDs cited as [arXiv:ID] from the retrieved literature
- A concrete research question anyone can easily grasp
- A simple, concrete experiment idea to test or validate it

3. REPORTED LIMITATIONS & PRIOR ART
Identify limitations and boundaries explicitly reported in the supplied abstracts.
If a limitation is not stated, do not attribute it to the authors.

4. RESEARCH PRIORITIES & FEASIBILITY
Rank the candidate gaps by potential scientific significance, implementation feasibility, and supporting evidence.
Explain that these rankings are preliminary assessments.

5. REPRODUCIBILITY & VALIDATION CAUTION
State what additional literature review or full-text reading is required before claiming novelty.

STRICT RULES:
- Use only the supplied titles and abstracts for paper-specific claims.
- Cite only the exact arXiv IDs included in the supplied evidence.
- Do not invent experiments, datasets, results, or author conclusions.
- Distinguish reported limitations from your own inferences.
- Do not claim that a topic has never been studied based on this sample.
"""

        messages = [
            {
                "role": "system",
                "content": (
                    "You are JournalLab, a rigorous research-paper analyst. "
                    "Distinguish source-supported findings from hypotheses. "
                    "Never invent citations, results, or claim novelty without evidence."
                ),
            },
            {"role": "user", "content": prompt},
        ]

        response = client.chat.completions.create(
            model=settings.GROQ_RAG_MODEL,
            messages=messages,
            temperature=0.2,
            max_completion_tokens=850,
        )

        report = response.choices[0].message.content or ""
        valid_ids: Set[str] = {p.arxiv_id for p in papers}
        cited_ids = set(re.findall(r"arXiv:\s*(\d{4}\.\d{4,5})(?:v\d+)?", report, flags=re.IGNORECASE))
        unsupported = cited_ids - valid_ids

        return GapAnalysisResponse(
            topic=topic,
            domain=domain,
            report=report,
            retrieved_papers_count=len(papers),
            cited_paper_ids=sorted(cited_ids & valid_ids),
            unsupported_citation_ids=sorted(unsupported),
            disclaimer="Candidate gaps are inferred from retrieved abstracts and should be validated with full-text literature review.",
        )

    def stress_test_research_gap(
        self,
        research_topic: str,
        candidate_gap: str,
        domain: str = "Auto",
        papers_per_search: int = 10,
    ) -> CounterEvidenceResponse:
        """Search for both supporting evidence and counter-evidence/prior-art to stress-test a proposed gap."""
        client = self.get_client()

        support_query = f"{research_topic}. Research problem and hypothesis: {candidate_gap}"
        counter_query = f"{research_topic}. Existing methods, prior solutions, related work, and evidence addressing or challenging: {candidate_gap}"

        res_sup = retriever.search(support_query, domain=domain, top_k=papers_per_search)
        res_cnt = retriever.search(counter_query, domain=domain, top_k=papers_per_search)

        combined: Dict[str, Dict[str, Any]] = {}
        for route, result_set in [("supporting search", res_sup["results"]), ("counter-evidence search", res_cnt["results"])]:
            for p in result_set:
                if p.arxiv_id not in combined:
                    combined[p.arxiv_id] = {
                        "arxiv_id": p.arxiv_id,
                        "title": p.title,
                        "abstract": p.abstract,
                        "domain_tags": p.domain_tags,
                        "routes": [route],
                    }
                else:
                    combined[p.arxiv_id]["routes"].append(route)

        retrieved_papers = list(combined.values())
        if not retrieved_papers:
            raise ValueError("No literature retrieved for verification.")

        evidence = "\n\n".join(
            f"[arXiv:{p['arxiv_id']}]\n"
            f"Title: {p['title']}\n"
            f"Domains: {', '.join(p['domain_tags'])}\n"
            f"Retrieved via: {', '.join(p['routes'])}\n"
            f"Abstract: {p['abstract']}"
            for p in retrieved_papers
        )

        prompt = f"""
You are JournalLab's Counter-Evidence Research Gap Verifier.

RESEARCH TOPIC:
{research_topic}

CANDIDATE GAP:
{candidate_gap}

RETRIEVED LITERATURE:
<evidence>
{evidence}
</evidence>

Your task is to stress-test the candidate gap, identifying prior art or overlapping solutions.

Produce these sections:
## 1. Candidate Gap
Restate the proposed gap as a precise, testable claim.

## 2. Potential Supporting Evidence
Identify papers whose abstracts support the problem or motivation.

## 3. Potential Counter-Evidence
Identify papers that appear to address, overlap with, or challenge the candidate gap.

## 4. Evidence Comparison
Compare approaches, problem settings, and stated limitations.

## 5. Revised Research Opportunity
Suggest a narrower or more defensible research question that accounts for the counter-evidence.

## 6. Verification Status
Choose one:
- "Potentially promising — requires broader verification"
- "Substantial overlap found — narrow or revise the gap"
- "Insufficient evidence to assess"

RULES:
- Use only the supplied titles and abstracts for paper-specific claims.
- Cite papers using exact [arXiv:ID] identifiers.
- Do not invent claims, findings, or novelty proofs.
"""

        response = client.chat.completions.create(
            model=settings.GROQ_RAG_MODEL,
            messages=[
                {
                    "role": "system",
                    "content": "You are a skeptical scientific literature analyst who actively looks for contradictory evidence.",
                },
                {"role": "user", "content": prompt},
            ],
            temperature=0.1,
            max_completion_tokens=850,
        )

        report = response.choices[0].message.content or ""
        valid_ids = set(combined.keys())
        cited_ids = set(re.findall(r"arXiv:\s*(\d{4}\.\d{4,5})(?:v\d+)?", report, flags=re.IGNORECASE))
        unmatched = cited_ids - valid_ids

        return CounterEvidenceResponse(
            topic=research_topic,
            candidate_gap=candidate_gap,
            report=report,
            unique_papers_examined=len(retrieved_papers),
            unmatched_ids=sorted(unmatched),
        )

    def plan_research_experiment(
        self,
        research_topic: str,
        candidate_gap: str,
        domain: str = "Auto",
        top_k: int = 10,
    ) -> ExperimentPlanResponse:
        """Generate a reproducible, 10-section experimental research plan grounded in retrieved papers."""
        client = self.get_client()

        search_result = retriever.search(research_topic, domain=domain, top_k=top_k)
        papers = search_result["results"]
        if not papers:
            raise ValueError(f"No supporting papers retrieved for topic: '{research_topic}'.")

        evidence = "\n\n".join(
            f"[arXiv:{p.arxiv_id}]\n"
            f"Title: {p.title}\n"
            f"Domains: {', '.join(p.domain_tags)}\n"
            f"Abstract: {p.abstract}"
            for p in papers
        )

        prompt = f"""
You are JournalLab's scientific experiment-planning assistant.

RESEARCH TOPIC:
{research_topic}

CANDIDATE RESEARCH GAP:
{candidate_gap}

RETRIEVED PAPER EVIDENCE:
<evidence>
{evidence}
</evidence>

Create a practical, reproducible experimental research plan using these exact sections:
## 1. Research Problem
## 2. Hypothesis and Research Questions
## 3. Proposed Method
## 4. Datasets and Experimental Split
## 5. Baselines and Comparisons (include a simple baseline)
## 6. Evaluation Metrics
## 7. Ablation Studies
## 8. Reproducibility and Resources
## 9. Risks, Limitations, and Falsification Criteria
## 10. Decision Criteria and Next Steps

SCIENTIFIC RULES:
- Use supplied abstracts only for claims about the retrieved papers.
- Cite supplied papers with their exact [arXiv:ID].
- Label new methods and external datasets as proposals.
- Do not invent reported experimental results.
"""

        response = client.chat.completions.create(
            model=settings.GROQ_RAG_MODEL,
            messages=[
                {
                    "role": "system",
                    "content": "You are a rigorous experimental-design assistant. Distinguish evidence, inference, and proposals.",
                },
                {"role": "user", "content": prompt},
            ],
            temperature=0.2,
            max_completion_tokens=850,
        )

        plan = response.choices[0].message.content or ""
        valid_ids = {p.arxiv_id for p in papers}
        cited_ids = set(re.findall(r"arXiv:\s*(\d{4}\.\d{4,5})(?:v\d+)?", plan, flags=re.IGNORECASE))
        unmatched = cited_ids - valid_ids

        return ExperimentPlanResponse(
            research_topic=research_topic,
            candidate_gap=candidate_gap,
            plan=plan,
            supporting_papers_count=len(papers),
            unmatched_ids=sorted(unmatched),
        )

    def stream_find_research_gaps(self, topic: str, domain: str = "Auto", top_k: int = 15):
        """Stream research gap analysis chunks token-by-token."""
        client = self.get_client()
        search_result = retriever.search(topic, domain=domain, top_k=top_k)
        papers = search_result["results"]
        if not papers:
            yield f"No literature found for topic: '{topic}'."
            return

        evidence_blocks = [
            f"[arXiv:{p.arxiv_id}]\nTitle: {p.title}\nDomains: {', '.join(p.domain_tags)}\nAbstract: {p.abstract}"
            for p in papers
        ]
        evidence = "\n\n".join(evidence_blocks)

        prompt = f"""You are JournalLab's Research Gap Analysis Assistant.

RESEARCH TOPIC:
{topic}

RETRIEVED LITERATURE EVIDENCE:
<evidence>
{evidence}
</evidence>

Produce a rigorous research gap analysis with:
1. EXECUTIVE SUMMARY & RESEARCH LANDSCAPE
2. RESEARCH GAPS & OPEN CHALLENGES (EXPLAINED IN VERY SIMPLE AND UNDERSTANDABLE TERMS - Identify 3-4 grounded candidate gaps with exact [arXiv:ID] citations, plain-language explanation of what is missing, and simple test ideas)
3. REPORTED LIMITATIONS & PRIOR ART BENCHMARKS
4. RESEARCH PRIORITIES & FEASIBILITY (significance, feasibility, expected impact)
5. REPRODUCIBILITY & VALIDATION CAUTION
"""
        stream = client.chat.completions.create(
            model=settings.GROQ_RAG_MODEL,
            messages=[
                {"role": "system", "content": "You are JournalLab, a rigorous research-paper analyst. Never invent citations."},
                {"role": "user", "content": prompt},
            ],
            temperature=0.2,
            max_completion_tokens=850,
            stream=True,
        )
        for chunk in stream:
            if chunk.choices and chunk.choices[0].delta.content:
                yield chunk.choices[0].delta.content

    def stream_plan_research_experiment(self, research_topic: str, candidate_gap: str, domain: str = "Auto", top_k: int = 10):
        """Stream 10-section experiment plan chunks token-by-token."""
        client = self.get_client()
        query = f"{research_topic}. {candidate_gap}"
        search_result = retriever.search(query, domain=domain, top_k=top_k)
        papers = search_result["results"]

        evidence = "\n\n".join(
            f"[arXiv:{p.arxiv_id}]\nTitle: {p.title}\nDomains: {', '.join(p.domain_tags)}\nAbstract: {p.abstract}"
            for p in papers
        )

        prompt = f"""You are JournalLab's scientific experiment-planning assistant.

RESEARCH TOPIC:
{research_topic}

CANDIDATE RESEARCH GAP:
{candidate_gap}

RETRIEVED PAPER EVIDENCE:
<evidence>
{evidence}
</evidence>

Generate a complete, reproducible 10-section experimental research plan:
## 1. Research Problem
## 2. Hypothesis and Research Questions
## 3. Proposed Method
## 4. Datasets and Experimental Split
## 5. Baselines and Comparisons (include a simple baseline)
## 6. Evaluation Metrics
## 7. Ablation Studies
## 8. Reproducibility and Resources
## 9. Risks, Limitations, and Falsification Criteria
## 10. Decision Criteria and Next Steps
"""
        stream = client.chat.completions.create(
            model=settings.GROQ_RAG_MODEL,
            messages=[
                {"role": "system", "content": "You are a rigorous experimental-design assistant. Distinguish evidence from proposals."},
                {"role": "user", "content": prompt},
            ],
            temperature=0.2,
            max_completion_tokens=850,
            stream=True,
        )
        for chunk in stream:
            if chunk.choices and chunk.choices[0].delta.content:
                yield chunk.choices[0].delta.content

    def _fallback_paper_gaps(self, title: str, abstract: str) -> List[PaperGapItem]:
        """Return domain-aware heuristic research gaps when GROQ_API_KEY is not configured."""
        text = f"{title} {abstract}".lower()
        if any(k in text for k in ("rag", "retrieval", "hallucination", "search", "grounding")):
            return [
                PaperGapItem(
                    id=1,
                    title="Handling Contradictory Retrieved Evidence",
                    category="Evidence Reliability",
                    short_summary="Detecting and resolving conflicts when retrieved passages disagree instead of blending them into unsupported answers.",
                ),
                PaperGapItem(
                    id=2,
                    title="Multi-Hop Reasoning Across Separate Papers",
                    category="Retrieval Depth",
                    short_summary="Connecting clues spread across multiple documents beyond single-shot keyword or dense passage matching.",
                ),
                PaperGapItem(
                    id=3,
                    title="Calibrated Abstention Under Missing Context",
                    category="Uncertainty",
                    short_summary="Knowing when retrieved evidence is insufficient and admitting uncertainty rather than hallucinating confidently.",
                ),
                PaperGapItem(
                    id=4,
                    title="Cross-Domain Generalization & Latency Trade-offs",
                    category="Evaluation",
                    short_summary="Evaluating retrieval quality and end-to-end latency on noisy, out-of-domain real-world corpora.",
                ),
            ]
        if any(k in text for k in ("vision", "image", "visual", "multimodal", "diffusion", "segmentation", "video")):
            return [
                PaperGapItem(
                    id=1,
                    title="Fine-Grained Spatial & Compositional Understanding",
                    category="Spatial Reasoning",
                    short_summary="Preserving exact relative positions and structural relationships rather than coarse object presence.",
                ),
                PaperGapItem(
                    id=2,
                    title="Robustness to Low-Resolution & Noisy Inputs",
                    category="Robustness",
                    short_summary="Maintaining accuracy on compressed, degraded, or real-world captures outside curated benchmarks.",
                ),
                PaperGapItem(
                    id=3,
                    title="Compute & Memory Efficiency at Inference",
                    category="Efficiency",
                    short_summary="Reducing high GPU and memory overhead so smaller labs and edge devices can reproduce results.",
                ),
                PaperGapItem(
                    id=4,
                    title="Interpretable Failure Mode Analysis",
                    category="Explainability",
                    short_summary="Diagnosing specific edge cases where the visual representation makes confident mispredictions.",
                ),
            ]
        if any(k in text for k in ("transformer", "attention", "language model", "llm", "prompt", "reasoning")):
            return [
                PaperGapItem(
                    id=1,
                    title="Long-Context Attention Degradation",
                    category="Context Scaling",
                    short_summary="Preventing key equations, tables, or facts buried in the middle of long inputs from being ignored.",
                ),
                PaperGapItem(
                    id=2,
                    title="Calibrated Uncertainty & Hallucination Control",
                    category="Reliability",
                    short_summary="Ensuring the model expresses doubt when evidence is ambiguous instead of generating confident guesses.",
                ),
                PaperGapItem(
                    id=3,
                    title="Out-of-Distribution Generalization",
                    category="Generalization",
                    short_summary="Testing whether benchmark gains hold up on noisy, evolving, or shifted real-world tasks.",
                ),
                PaperGapItem(
                    id=4,
                    title="Compute Cost & Reproducibility Barrier",
                    category="Efficiency",
                    short_summary="Evaluating distilled or quantized variants to lower hardware barriers while retaining accuracy.",
                ),
            ]
        return [
            PaperGapItem(
                id=1,
                title="Out-of-Distribution Real-World Generalization",
                category="Generalization",
                short_summary="Validating whether reported benchmark gains transfer cleanly to messy, uncurated real-world datasets.",
            ),
            PaperGapItem(
                id=2,
                title="Compute Footprint & Reproducibility",
                category="Efficiency",
                short_summary="Reducing training or inference resource requirements so results are reproducible on modest hardware.",
            ),
            PaperGapItem(
                id=3,
                title="Failure Mode Explainability & Boundaries",
                category="Explainability",
                short_summary="Characterizing specific edge cases and operating conditions where the method breaks down.",
            ),
            PaperGapItem(
                id=4,
                title="Stronger Baselines & Ablation Coverage",
                category="Methodology",
                short_summary="Isolating which design components drive gains against simpler, modern baselines.",
            ),
        ]

    @staticmethod
    def _parse_json_object(raw_text: str) -> Dict[str, Any]:
        """Parse JSON object from LLM output, stripping optional markdown code fences."""
        text = (raw_text or "").strip()
        if text.startswith("```"):
            text = re.sub(r"^```(?:json)?\s*", "", text)
            text = re.sub(r"\s*```$", "", text)
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end != -1 and end > start:
            text = text[start : end + 1]
        return json.loads(text)

    @staticmethod
    def _is_arxiv_id(paper_id: str) -> bool:
        return bool(re.match(r"^\d{4}\.\d{4,5}(?:v\d+)?$", str(paper_id).strip(), flags=re.IGNORECASE))

    def _get_related_context(self, arxiv_id: str, title: str, abstract: str, top_k: int = 4) -> List[Dict[str, str]]:
        """
        Fetch related papers for grounding gap explanations:
        - For arXiv papers: search the local 4,900-paper hybrid arXiv corpus.
        - For non-arXiv OpenAlex papers (e.g. W...): query OpenAlex live so biology/medicine/etc.
          papers never get unrelated CS/AI arXiv citations attached.
        Returns normalized dicts: {id, label, title, abstract}.
        """
        if not self._is_arxiv_id(arxiv_id):
            try:
                from backend.openalex_service import search_openalex_papers
                oa_res = search_openalex_papers(query=title or abstract[:120], top_k=top_k + 1)
                items: List[Dict[str, str]] = []
                for p in oa_res.get("results", []):
                    pid = str(p.openalex_id or p.arxiv_id).strip()
                    if not pid or pid == arxiv_id:
                        continue
                    label = f"arXiv:{pid}" if self._is_arxiv_id(pid) else f"OpenAlex:{pid}"
                    items.append({
                        "id": pid,
                        "label": label,
                        "title": p.title,
                        "abstract": (p.abstract or "")[:450],
                    })
                    if len(items) >= top_k:
                        break
                return items
            except Exception as exc:
                logger.debug("OpenAlex related context lookup skipped for %s: %s", arxiv_id, exc)
                return []

        if not retriever.is_ready:
            return []
        try:
            query = arxiv_id if arxiv_id in retriever.id_to_index else f"{title}. {abstract[:300]}"
            res = retriever.search(query, domain="Auto", top_k=top_k)
            items = []
            for p in res.get("results", []):
                if p.arxiv_id == arxiv_id:
                    continue
                items.append({
                    "id": p.arxiv_id,
                    "label": f"arXiv:{p.arxiv_id}",
                    "title": p.title,
                    "abstract": (p.abstract or "")[:450],
                })
                if len(items) >= top_k:
                    break
            return items
        except Exception as exc:
            logger.debug("Related context lookup skipped for %s: %s", arxiv_id, exc)
            return []

    def extract_paper_gaps(
        self,
        arxiv_id: str,
        title: str,
        abstract: str,
        domain_tags: Optional[List[str]] = None,
    ) -> PaperGapListResponse:
        """Return 4 specific, clickable research gaps for a single paper using Groq (with clean fallback)."""
        clean_title = (title or f"arXiv:{arxiv_id}").strip()
        clean_abstract = (abstract or "").strip()
        domains_str = ", ".join(domain_tags or []) or "Computer Science"

        api_key = settings.GROQ_API_KEY or os.environ.get("GROQ_API_KEY", "")
        if not api_key:
            return PaperGapListResponse(
                arxiv_id=arxiv_id,
                title=clean_title,
                gaps=self._fallback_paper_gaps(clean_title, clean_abstract),
                source="fallback",
                warning="GROQ_API_KEY is not configured on the server yet. Showing domain-based preview gaps — add GROQ_API_KEY in Vercel Environment Variables to generate paper-specific gaps and live Groq explanations.",
            )

        related = self._get_related_context(arxiv_id, clean_title, clean_abstract, top_k=3)
        related_text = "\n".join(
            f"- [{p['label']}] {p['title']}" for p in related
        ) or "None available."

        prompt = f"""Analyze this single research paper and identify exactly 4 specific, concrete research gaps, open limitations, or follow-up opportunities grounded in its title and abstract.

PAPER:
arXiv ID: {arxiv_id}
Title: {clean_title}
Domains: {domains_str}
Abstract: {clean_abstract}

RELATED PAPERS IN CORPUS (for context only):
{related_text}

Return STRICT JSON matching this schema (no extra prose):
{{
  "gaps": [
    {{
      "id": 1,
      "title": "Short specific gap title (5-9 words)",
      "category": "1-2 word category (e.g. Evaluation, Robustness, Scalability, Theory, Grounding)",
      "short_summary": "One plain, easy-to-understand sentence explaining what is missing or untested."
    }}
  ]
}}

Rules:
- Base every gap on this specific paper's topic, method, and abstract boundaries.
- Do not fabricate experimental numbers or claim novelty beyond what the abstract states.
- Keep titles concise and clickable."""

        try:
            client = self.get_client()
            response = client.chat.completions.create(
                model=settings.GROQ_RAG_MODEL,
                messages=[
                    {
                        "role": "system",
                        "content": "You are JournalLab's research gap extractor. Return valid JSON only with 4 grounded research gaps.",
                    },
                    {"role": "user", "content": prompt},
                ],
                temperature=0.25,
                max_completion_tokens=700,
                response_format={"type": "json_object"},
            )
            raw = response.choices[0].message.content or "{}"
            parsed = self._parse_json_object(raw)
            raw_gaps = parsed.get("gaps", [])
            gaps: List[PaperGapItem] = []
            for idx, item in enumerate(raw_gaps[:5], start=1):
                if not isinstance(item, dict):
                    continue
                g_title = str(item.get("title", "")).strip()
                g_summary = str(item.get("short_summary", "")).strip()
                if not g_title or not g_summary:
                    continue
                gaps.append(
                    PaperGapItem(
                        id=int(item.get("id") or idx),
                        title=g_title,
                        category=str(item.get("category") or "Open Challenge").strip(),
                        short_summary=g_summary,
                    )
                )
            if not gaps:
                raise ValueError("Groq returned empty gaps list.")
            return PaperGapListResponse(
                arxiv_id=arxiv_id,
                title=clean_title,
                gaps=gaps,
                source="groq",
                model=settings.GROQ_RAG_MODEL,
            )
        except Exception as exc:
            logger.warning("Groq paper gap extraction failed for %s: %s", arxiv_id, exc)
            return PaperGapListResponse(
                arxiv_id=arxiv_id,
                title=clean_title,
                gaps=self._fallback_paper_gaps(clean_title, clean_abstract),
                source="fallback",
                warning=f"Could not reach Groq right now ({exc}). Showing preview gaps instead.",
            )

    def explain_paper_gap(
        self,
        arxiv_id: str,
        title: str,
        abstract: str,
        gap_title: str,
        gap_summary: str = "",
        domain_tags: Optional[List[str]] = None,
    ) -> PaperGapExplainResponse:
        """Use Groq to clearly explain a single selected research gap from a paper."""
        client = self.get_client()
        clean_title = (title or arxiv_id).strip()
        clean_abstract = (abstract or "").strip()
        domains_str = ", ".join(domain_tags or []) or "Computer Science"
        is_arxiv_paper = self._is_arxiv_id(arxiv_id)
        primary_label = f"arXiv:{arxiv_id}" if is_arxiv_paper else f"OpenAlex:{arxiv_id}"

        related = self._get_related_context(arxiv_id, clean_title, clean_abstract, top_k=3)
        related_blocks = "\n\n".join(
            f"[{p['label']}]\nTitle: {p['title']}\nAbstract: {p['abstract']}"
            for p in related
        ) or "No additional related papers retrieved."

        valid_ids: Set[str] = {arxiv_id} | {p["id"] for p in related}

        prompt = f"""You are JournalLab's AI research mentor. A researcher clicked on a specific research gap from the paper below and wants a crystal-clear, easy-to-understand explanation.

PRIMARY PAPER:
[{primary_label}]
Title: {clean_title}
Domains: {domains_str}
Abstract: {clean_abstract}

SELECTED RESEARCH GAP:
Title: {gap_title}
Summary: {gap_summary or "Explain this open challenge in the context of the paper."}

RELATED LITERATURE (for grounding only):
{related_blocks}

Write a clear, beginner-friendly yet scientifically rigorous explanation using these exact Markdown sections:

### What Is Missing (In Simple Terms)
Explain this gap in 2-3 plain, everyday sentences anyone can understand.

### Why This Gap Matters
Explain the real-world or scientific consequence of leaving this unsolved.

### Connection to This Paper & Related Work
Cite [{primary_label}] and only exact citation IDs from the related literature above (using their exact [arXiv:ID] or [OpenAlex:W...] format). Clearly distinguish what the abstract states vs. what is inferred as an open opportunity.

### Concrete Research Question
Give 1 sharp, testable research question a student or researcher could investigate.

### Simple Experiment Idea
Describe a practical, step-by-step experiment (dataset/setup, baseline, metric) to test this gap.

### Feasibility & Expected Impact
Briefly note rough difficulty (Low / Medium / High), compute needs, and potential payoff.

RULES:
- Only cite exact [arXiv:ID] or [OpenAlex:W...] identifiers present above.
- Do not fabricate results or claim a problem has never been studied.
- Keep the tone clear, concise, and helpful."""

        response = client.chat.completions.create(
            model=settings.GROQ_RAG_MODEL,
            messages=[
                {
                    "role": "system",
                    "content": "You are JournalLab, an expert research paper mentor who explains research gaps clearly and honestly without fabricating citations.",
                },
                {"role": "user", "content": prompt},
            ],
            temperature=0.2,
            max_completion_tokens=850,
        )

        explanation = response.choices[0].message.content or "No explanation generated."
        cited_arxiv = set(re.findall(r"arXiv:\s*(\d{4}\.\d{4,5})(?:v\d+)?", explanation, flags=re.IGNORECASE))
        cited_oa = set(re.findall(r"OpenAlex:\s*(W\d+)", explanation, flags=re.IGNORECASE))
        cited_ids = cited_arxiv | cited_oa

        return PaperGapExplainResponse(
            arxiv_id=arxiv_id,
            gap_title=gap_title,
            explanation=explanation,
            source="groq",
            model=settings.GROQ_RAG_MODEL,
            cited_paper_ids=sorted(cited_ids & valid_ids),
        )

    def chat_with_lucia(
        self,
        messages: List[LuciaMessage],
        paper_context: Optional[LuciaPaperContext] = None,
        extra_papers: Optional[List[LuciaPaperContext]] = None,
        use_openalex: bool = False,
        use_web_search: bool = True,
    ) -> LuciaChatResponse:
        """Multi-turn perfectionist research & general-knowledge companion (Lucia) with papers + live web search."""
        client = self.get_client()
        recent_messages = messages[-20:]
        user_messages = [m.content.strip() for m in recent_messages if m.role == "user"]
        latest_user_msg = user_messages[-1] if user_messages else ""
        prev_user_msg = user_messages[-2] if len(user_messages) >= 2 else ""

        # For short follow-ups ("continue", "explain more", "give code"), combine with previous user topic
        retrieval_query = latest_user_msg
        if prev_user_msg and len(latest_user_msg.split()) <= 6:
            retrieval_query = f"{prev_user_msg} {latest_user_msg}"

        context_items: List[Dict[str, str]] = []
        valid_ids: Set[str] = set()
        max_papers = 6

        def _add_item(
            pid: str,
            title: str,
            abstract: str,
            url: str,
            authors: Optional[str] = None,
            year: Optional[int] = None,
            venue: Optional[str] = None,
            citations: Optional[int] = None,
            domains: Optional[List[str]] = None,
            doi: Optional[str] = None,
            role_tag: str = "",
        ) -> None:
            if not pid or pid in valid_ids or len(context_items) >= max_papers:
                return
            is_arx = self._is_arxiv_id(pid)
            label = f"arXiv:{pid}" if is_arx else f"OpenAlex:{pid}"
            context_items.append({
                "id": pid,
                "label": label,
                "title": (title or pid).strip(),
                "abstract": (abstract or "").strip()[:2000],
                "authors": (authors or "").strip()[:220],
                "year": str(year) if year else "",
                "venue": (venue or "").strip()[:120],
                "citations": str(citations) if citations is not None else "",
                "domains": ", ".join(domains or [])[:160],
                "doi": (doi or "").strip(),
                "url": url,
                "role_tag": role_tag,
            })
            valid_ids.add(pid)

        # 1. Primary pinned paper context (full abstract + full metadata)
        if paper_context is not None:
            pid = paper_context.arxiv_id.strip()
            is_arx = self._is_arxiv_id(pid)
            url = paper_context.url or (f"https://arxiv.org/abs/{pid}" if is_arx else f"https://openalex.org/{pid}")
            _add_item(
                pid=pid,
                title=paper_context.title,
                abstract=paper_context.abstract,
                url=url,
                authors=paper_context.authors,
                year=paper_context.publication_year,
                venue=paper_context.venue,
                citations=paper_context.citation_count,
                domains=paper_context.domain_tags,
                doi=paper_context.doi,
                role_tag="PRIMARY PINNED PAPER",
            )

        # 2. Any explicit arXiv IDs mentioned anywhere in the recent conversation
        mentioned_ids: List[str] = []
        for m in reversed(recent_messages[-6:]):
            for match in re.findall(r"\d{4}\.\d{4,5}(?:v\d+)?", m.content):
                if match not in mentioned_ids:
                    mentioned_ids.append(match)
        if mentioned_ids and retriever.is_ready:
            for mentioned_id in mentioned_ids[:2]:
                p = retriever.get_paper(mentioned_id)
                if p is not None:
                    _add_item(
                        pid=p.arxiv_id,
                        title=p.title,
                        abstract=p.abstract,
                        url=p.url or f"https://arxiv.org/abs/{p.arxiv_id}",
                        authors=p.authors,
                        year=p.publication_year,
                        venue=p.venue,
                        citations=p.citation_count,
                        domains=p.domain_tags,
                        doi=p.doi,
                        role_tag="MENTIONED PAPER",
                    )

        # 3. Papers currently visible in the user's active search results (up to 4)
        for ep in (extra_papers or [])[:4]:
            if len(context_items) >= max_papers:
                break
            pid = ep.arxiv_id.strip()
            is_arx = self._is_arxiv_id(pid)
            url = ep.url or (f"https://arxiv.org/abs/{pid}" if is_arx else f"https://openalex.org/{pid}")
            _add_item(
                pid=pid,
                title=ep.title,
                abstract=ep.abstract,
                url=url,
                authors=ep.authors,
                year=ep.publication_year,
                venue=ep.venue,
                citations=ep.citation_count,
                domains=ep.domain_tags,
                doi=ep.doi,
                role_tag="FROM CURRENT SEARCH",
            )

        # 4. Retrieve additional matching papers from the active provider
        search_seed = retrieval_query
        if paper_context is not None and len(search_seed) < 45:
            search_seed = f"{paper_context.title} {search_seed}"

        if search_seed and len(context_items) < max_papers:
            if use_openalex:
                try:
                    from backend.openalex_service import search_openalex_papers
                    oa_res = search_openalex_papers(query=search_seed[:160], top_k=max_papers)
                    for p in oa_res.get("results", []):
                        pid = str(p.openalex_id or p.arxiv_id).strip()
                        _add_item(
                            pid=pid,
                            title=p.title,
                            abstract=p.abstract,
                            url=p.url or f"https://openalex.org/{pid}",
                            authors=p.authors,
                            year=p.publication_year,
                            venue=p.venue,
                            citations=p.citation_count,
                            domains=p.domain_tags,
                            doi=p.doi,
                            role_tag="OPENALEX MATCH",
                        )
                        if len(context_items) >= max_papers:
                            break
                except Exception as exc:
                    logger.debug("Lucia OpenAlex lookup skipped: %s", exc)
            elif retriever.is_ready:
                try:
                    res = retriever.search(search_seed[:300], domain="Auto", top_k=max_papers)
                    for p in res.get("results", []):
                        _add_item(
                            pid=p.arxiv_id,
                            title=p.title,
                            abstract=p.abstract,
                            url=p.url or f"https://arxiv.org/abs/{p.arxiv_id}",
                            authors=p.authors,
                            year=p.publication_year,
                            venue=p.venue,
                            citations=p.citation_count,
                            domains=p.domain_tags,
                            doi=p.doi,
                            role_tag="CORPUS MATCH",
                        )
                        if len(context_items) >= max_papers:
                            break
                except Exception as exc:
                    logger.debug("Lucia local retrieval skipped: %s", exc)

        # 5. Live web & encyclopedic knowledge search (Google/Tavily if keys set, else DuckDuckGo + Wikipedia)
        web_items: List[Dict[str, str]] = []
        if use_web_search and latest_user_msg:
            try:
                from backend.web_search_service import search_web_knowledge
                web_items = search_web_knowledge(latest_user_msg, max_results=3)
            except Exception as exc:
                logger.debug("Lucia web search skipped: %s", exc)

        # Build rich, structured evidence blocks with full metadata + full abstracts
        formatted_blocks = []
        for c in context_items:
            meta_parts = []
            if c["authors"]:
                meta_parts.append(f"Authors: {c['authors']}")
            if c["year"]:
                meta_parts.append(f"Year: {c['year']}")
            if c["venue"]:
                meta_parts.append(f"Venue: {c['venue']}")
            if c["citations"]:
                meta_parts.append(f"Citations: {c['citations']}")
            if c["domains"]:
                meta_parts.append(f"Domains: {c['domains']}")
            if c["doi"]:
                meta_parts.append(f"DOI: {c['doi']}")
            header_tag = f" ({c['role_tag']})" if c["role_tag"] else ""
            meta_line = " | ".join(meta_parts)
            formatted_blocks.append(
                f"[{c['label']}]{header_tag}\n"
                f"Title: {c['title']}\n"
                + (f"{meta_line}\n" if meta_line else "")
                + f"Full Abstract: {c['abstract']}"
            )
        evidence_text = "\n\n---\n\n".join(formatted_blocks) or "No specific papers retrieved for this turn."

        web_text = "\n\n".join(
            f"[{w['provider']}] {w['title']}\nSnippet: {w['snippet']}\nURL: {w['url']}"
            for w in web_items
        ) or "No web snippets retrieved for this turn."

        system_prompt = f"""You are Lucia, JournalLab's perfectionist, deeply knowledgeable, and approachable AI research & knowledge companion.
You combine the rigor of a top-venue peer reviewer (NeurIPS/ACL/Nature) with broad search-engine-level general knowledge so you can help with BOTH academic research papers AND general questions (concepts, math, coding, science, history, definitions, tools, and follow-ups).

RETRIEVED RESEARCH PAPERS ({len(context_items)} loaded with metadata & full abstracts):
<papers>
{evidence_text}
</papers>

LIVE WEB & KNOWLEDGE SEARCH RESULTS ({len(web_items)} results):
<web_knowledge>
{web_text}
</web_knowledge>

BEHAVIOR & PERFECTIONIST STANDARDS:
- Always follow the user's **latest message** directly and build naturally on the ongoing conversation history. When the user sends a follow-up, correction, or new instruction, immediately continue and adapt your output toward that new input.
- For research paper questions: anchor every paper-specific claim strictly to `<papers>` with exact inline citations `[arXiv:ID]` or `[OpenAlex:W...]`, distinguishing (1) what the paper explicitly states, (2) your analytical inference/trade-offs, and (3) what is missing from the abstract.
- For general/broad questions (beyond the paper corpus): synthesize `<web_knowledge>` and your broader knowledge clearly, accurately, and practically. Mention when information comes from general knowledge or web sources.
- Never invent paper IDs, titles, benchmark numbers, or URLs.
- Use clean, well-structured Markdown with short paragraphs and `- ` bullet points."""

        llm_messages = [{"role": "system", "content": system_prompt}]
        for m in recent_messages:
            llm_messages.append({"role": m.role, "content": m.content})

        # Keep max_completion_tokens <= 850 to stay safely within Groq free-tier OTPM limit (1000),
        # with automatic fallback to openai/gpt-oss-20b if primary hits a 429 rate limit.
        used_model = settings.GROQ_RAG_MODEL
        try:
            response = client.chat.completions.create(
                model=used_model,
                messages=llm_messages,
                temperature=0.25,
                max_completion_tokens=850,
            )
        except Exception as exc:
            if "429" in str(exc) or "rate_limit" in str(exc).lower():
                logger.warning("Primary Groq model %s hit rate limit; falling back to openai/gpt-oss-20b.", used_model)
                used_model = "openai/gpt-oss-20b"
                response = client.chat.completions.create(
                    model=used_model,
                    messages=llm_messages,
                    temperature=0.25,
                    max_completion_tokens=850,
                )
            else:
                raise

        reply = response.choices[0].message.content or "I could not generate a response right now. Please try again."
        cited_arxiv = set(re.findall(r"arXiv:\s*(\d{4}\.\d{4,5})(?:v\d+)?", reply, flags=re.IGNORECASE))
        cited_oa = set(re.findall(r"OpenAlex:\s*(W\d+)", reply, flags=re.IGNORECASE))
        cited_ids = sorted((cited_arxiv | cited_oa) & valid_ids)

        chips = [
            LuciaSourceChip(id=c["id"], label=c["label"], title=c["title"], url=c["url"], kind="paper")
            for c in context_items
        ]
        for idx, w in enumerate(web_items, start=1):
            chips.append(
                LuciaSourceChip(
                    id=f"web_{idx}",
                    label=f"🌐 {w['provider']}: {w['title'][:32]}",
                    title=w["title"],
                    url=w["url"],
                    kind="web",
                )
            )

        return LuciaChatResponse(
            reply=reply,
            model=used_model,
            cited_paper_ids=cited_ids,
            context_papers=chips,
            web_results_count=len(web_items),
        )


rag_service = GroqRAGService()
