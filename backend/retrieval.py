import gzip
import json
import logging
import math
import re
import unicodedata
import xml.etree.ElementTree as ET
from collections import Counter
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import requests

from backend.config import settings
from backend.schemas import PaperMetadata

logger = logging.getLogger("journallab.retrieval")

CATEGORY_TO_DOMAIN: Dict[str, str] = {
    "cs.LG": "Machine Learning",
    "stat.ML": "Machine Learning",
    "cs.CV": "Computer Vision",
    "eess.IV": "Computer Vision",
    "cs.CL": "Natural Language Processing",
    "cs.AI": "Artificial Intelligence",
    "cs.NE": "Artificial Intelligence",
    "cs.RO": "Robotics",
    "cs.CR": "Cybersecurity",
    "cs.IR": "Information Retrieval",
    "eess.AS": "Speech & Audio",
    "cs.SD": "Speech & Audio",
    "cs.SE": "Software Engineering",
    "cs.DB": "Databases",
    "cs.HC": "Human-Computer Interaction",
    "cs.GR": "Graphics & Multimedia",
    "cs.MM": "Graphics & Multimedia",
    "eess.SP": "Signal Processing",
    "cs.DC": "Distributed Systems",
    "cs.CY": "Computers & Society",
}

ALL_DOMAINS = "All domains"
AUTO_DOMAIN = "Auto"
OTHER_DOMAIN = "Other / Interdisciplinary"

_DEFAULT_TOKEN_RE = re.compile(r"(?u)\b\w\w+\b")


def normalize_arxiv_id(value: Any) -> str:
    """Normalize user input or dataset ID to canonical arXiv format (e.g. 2006.07909)."""
    text = str(value).strip().lower()
    text = re.sub(r"^https?://arxiv\.org/(abs|pdf)/", "", text)
    text = re.sub(r"^arxiv:\s*", "", text)
    text = re.sub(r"\.pdf$", "", text)
    return re.sub(r"v\d+$", "", text).strip()


def extract_domains(row: Any) -> List[str]:
    """Map primary_category and categories into human-friendly research domains."""
    if isinstance(row, dict):
        text = f"{row.get('primary_category', '')} {row.get('categories', '')}"
    elif hasattr(row, "get"):
        text = f"{row.get('primary_category', '')} {row.get('categories', '')}"
    else:
        p_cat = getattr(row, "primary_category", "")
        cats = getattr(row, "categories", "")
        text = f"{p_cat} {cats}"

    category_ids = set(re.findall(r"[a-z]+(?:-[a-z]+)?\.[A-Z]{2}", str(text)))
    domains = sorted({CATEGORY_TO_DOMAIN[c] for c in category_ids if c in CATEGORY_TO_DOMAIN})
    return domains or [OTHER_DOMAIN]


def _is_nan(val: Any) -> bool:
    if val is None:
        return True
    try:
        return bool(np.isnan(val))
    except (TypeError, ValueError):
        return False


def fetch_arxiv_paper_live(arxiv_id: str) -> Optional[Dict[str, Any]]:
    """Fetch live paper metadata from official arXiv Atom API as resilient fallback."""
    norm_id = normalize_arxiv_id(arxiv_id)
    url = f"https://export.arxiv.org/api/query?id_list={norm_id}"
    try:
        resp = requests.get(
            url,
            timeout=6,
            headers={"User-Agent": "JournalLab/1.0 (academic search fallback)"},
        )
        if resp.status_code != 200:
            return None
        root = ET.fromstring(resp.content)
        atom_ns = {"atom": "http://www.w3.org/2005/Atom", "arxiv": "http://arxiv.org/schemas/atom"}
        entry = root.find("atom:entry", atom_ns)
        if entry is None:
            return None

        title_el = entry.find("atom:title", atom_ns)
        summary_el = entry.find("atom:summary", atom_ns)
        if title_el is None or summary_el is None:
            return None

        title = " ".join(title_el.text.split()) if title_el.text else ""
        if not title or "Error" in title:
            return None

        summary = " ".join(summary_el.text.split()) if summary_el.text else ""

        authors = [
            a.find("atom:name", atom_ns).text
            for a in entry.findall("atom:author", atom_ns)
            if a.find("atom:name", atom_ns) is not None and a.find("atom:name", atom_ns).text
        ]
        authors_str = ", ".join(authors) if authors else "Unknown Authors"

        published_el = entry.find("atom:published", atom_ns)
        pub_year = int(published_el.text[:4]) if published_el is not None and published_el.text else None

        primary_cat_el = entry.find("arxiv:primary_category", atom_ns)
        primary_cat = primary_cat_el.attrib.get("term", "") if primary_cat_el is not None else ""

        categories = [c.attrib.get("term", "") for c in entry.findall("atom:category", atom_ns)]
        cat_str = " ".join(categories)

        domain_tags = extract_domains({"primary_category": primary_cat, "categories": cat_str})

        doi_el = entry.find("arxiv:doi", atom_ns)
        doi = doi_el.text if doi_el is not None else None

        return {
            "arxiv_id": norm_id,
            "title": title,
            "abstract": summary,
            "authors": authors_str,
            "categories": cat_str,
            "primary_category": primary_cat,
            "publication_year": pub_year,
            "doi": doi,
            "url": f"https://arxiv.org/abs/{norm_id}",
            "pdf_url": f"https://arxiv.org/pdf/{norm_id}.pdf",
            "s2_citation_count": 0,
            "s2_venue": "arXiv",
            "domain_tags": domain_tags,
        }
    except Exception as exc:
        logger.warning("Failed to fetch live arXiv metadata for %s: %s", norm_id, exc)
        return None


def generate_bibtex(paper: Any) -> str:
    """Generate clean BibTeX citation string for a paper."""
    if hasattr(paper, "model_dump"):
        d = paper.model_dump()
    elif isinstance(paper, dict):
        d = paper
    else:
        d = dict(paper)

    arxiv_id = str(d.get("arxiv_id", "")).strip()
    clean_id = re.sub(r"[^a-zA-Z0-9]", "_", arxiv_id)
    title = str(d.get("title", "")).strip()
    authors = str(d.get("authors", "")).strip() or "Unknown Authors"
    if "," in authors and " and " not in authors:
        authors_bib = " and ".join([a.strip() for a in authors.split(",") if a.strip()])
    else:
        authors_bib = authors
    year = d.get("publication_year") or "Unknown"
    url = d.get("url") or f"https://arxiv.org/abs/{arxiv_id}"

    return (
        f"@article{{arxiv_{clean_id},\n"
        f"  title={{{{{title}}}}},\n"
        f"  author={{{authors_bib}}},\n"
        f"  journal={{arXiv preprint arXiv:{arxiv_id}}},\n"
        f"  year={{{year}}},\n"
        f"  url={{{url}}}\n"
        f"}}"
    )


class LiteTfidfEngine:
    """Zero-scipy, zero-sklearn pure-NumPy TF-IDF query scorer over a precomputed CSR matrix."""

    def __init__(
        self,
        vocab: Dict[str, int],
        idf: np.ndarray,
        ngram_range: Tuple[int, int],
        sublinear_tf: bool,
        stop_words: set[str],
        token_pattern: str,
        data: np.ndarray,
        indices: np.ndarray,
        indptr: np.ndarray,
        shape: Tuple[int, int],
    ) -> None:
        self.vocab = vocab
        self.idf = idf.astype(np.float32)
        self.ngram_range = ngram_range
        self.sublinear_tf = sublinear_tf
        self.stop_words = stop_words
        self.token_re = re.compile(token_pattern) if token_pattern else _DEFAULT_TOKEN_RE

        self.data = data.astype(np.float32)
        self.indices = indices.astype(np.int32)
        self.indptr = indptr.astype(np.int32)
        self.n_docs, self.n_vocab = int(shape[0]), int(shape[1])

        # Precompute row ID for every non-zero entry so sparse dot products run in <0.5ms
        self.doc_ids = np.repeat(np.arange(self.n_docs, dtype=np.int32), np.diff(self.indptr))

    @staticmethod
    def _strip_accents_unicode(text: str) -> str:
        normalized = unicodedata.normalize("NFKD", text)
        return "".join(c for c in normalized if not unicodedata.combining(c))

    def _tokenize(self, text: str) -> List[str]:
        cleaned = self._strip_accents_unicode(text.lower())
        tokens = [t for t in self.token_re.findall(cleaned) if t not in self.stop_words]
        min_n, max_n = self.ngram_range
        if max_n == 1:
            return tokens
        ngrams: List[str] = []
        n_tok = len(tokens)
        if min_n == 1:
            ngrams.extend(tokens)
        for k in range(max(2, min_n), max_n + 1):
            for i in range(n_tok - k + 1):
                ngrams.append(" ".join(tokens[i : i + k]))
        return ngrams

    def score_query(self, query: str) -> np.ndarray:
        """Return cosine similarity score for every document in the corpus."""
        tokens = self._tokenize(query)
        if not tokens:
            return np.zeros(self.n_docs, dtype=np.float32)

        counts: Counter[int] = Counter()
        vocab = self.vocab
        for tok in tokens:
            idx = vocab.get(tok)
            if idx is not None:
                counts[idx] += 1

        if not counts:
            return np.zeros(self.n_docs, dtype=np.float32)

        q_indices = np.fromiter(counts.keys(), dtype=np.int32, count=len(counts))
        q_tfs = np.fromiter(counts.values(), dtype=np.float32, count=len(counts))
        if self.sublinear_tf:
            q_tfs = 1.0 + np.log(q_tfs)
        q_weights = q_tfs * self.idf[q_indices]
        norm = float(np.linalg.norm(q_weights))
        if norm <= 0.0:
            return np.zeros(self.n_docs, dtype=np.float32)
        q_weights /= norm

        # Sparse query lookup vector for O(nnz) vectorized filter -> fast bincount dot product
        q_dense = np.zeros(self.n_vocab, dtype=np.float32)
        q_dense[q_indices] = q_weights

        entry_q = q_dense[self.indices]
        mask = entry_q != 0.0
        if not np.any(mask):
            return np.zeros(self.n_docs, dtype=np.float32)

        weighted = self.data[mask] * entry_q[mask]
        scores = np.bincount(self.doc_ids[mask], weights=weighted, minlength=self.n_docs)
        return scores.astype(np.float32)


class JournalLabRetriever:
    """
    Production hybrid retrieval engine (TF-IDF + 384-d MiniLM semantic embeddings + RRF).

    Designed to run comfortably inside Vercel Serverless Functions (<100 MB RAM) and
    Render Free (512 MB RAM) without loading PyTorch or SentenceTransformers into memory:
      1. Compact pickle-free artifacts (JSON.gz + pure NumPy CSR + fp16 embeddings).
      2. arXiv ID queries use the exact precomputed 384-d MiniLM embedding.
      3. Natural language queries use:
         - Hugging Face Router API (exact MiniLM-L6-v2) when HF_TOKEN is configured, OR
         - Local SentenceTransformer when USE_LOCAL_ENCODER=1 and installed, OR
         - Fast Pseudo-Relevance Feedback (Rocchio centroid) directly in the 384-d MiniLM
           embedding space (zero external API calls, zero extra RAM, <1ms latency).
    """

    def __init__(self) -> None:
        self.papers: Optional[List[Dict[str, Any]]] = None
        self.lite_tfidf: Optional[LiteTfidfEngine] = None
        self.tfidf_vectorizer = None  # legacy fallback only
        self.tfidf_matrix = None  # legacy fallback only
        self.semantic_embeddings: Optional[np.ndarray] = None
        self.paper_ids: List[str] = []
        self.id_to_index: Dict[str, int] = {}
        self.domain_to_indices: Dict[str, List[int]] = {}
        self.encoder = None
        self.is_ready: bool = False
        self.artifact_mode: str = "uninitialized"

    def load_artifacts(self) -> None:
        """Load precomputed offline indices into memory (prefers compact pickle-free artifacts)."""
        if (
            settings.CATALOG_LITE_PATH.exists()
            and settings.TFIDF_VOCAB_LITE_PATH.exists()
            and settings.TFIDF_CSR_LITE_PATH.exists()
            and settings.SEMANTIC_EMBEDDINGS_FP16_PATH.exists()
        ):
            self._load_lite_artifacts()
            return

        # Fallback: legacy joblib/scipy artifacts (for local dev before running export script)
        self._load_legacy_artifacts()

    def _load_lite_artifacts(self) -> None:
        logger.info("Loading compact serverless artifacts from %s...", settings.MODELS_DIR)
        with gzip.open(settings.CATALOG_LITE_PATH, "rt", encoding="utf-8") as f:
            records = json.load(f)
        self.papers = records
        self.paper_ids = [str(r.get("arxiv_id", "")).strip() for r in records]

        with gzip.open(settings.TFIDF_VOCAB_LITE_PATH, "rt", encoding="utf-8") as f:
            tfidf_meta = json.load(f)
        with np.load(settings.TFIDF_CSR_LITE_PATH) as csr_data:
            self.lite_tfidf = LiteTfidfEngine(
                vocab=tfidf_meta["vocab"],
                idf=np.asarray(tfidf_meta["idf"], dtype=np.float32),
                ngram_range=tuple(tfidf_meta.get("ngram_range", [1, 2])),
                sublinear_tf=bool(tfidf_meta.get("sublinear_tf", True)),
                stop_words=set(tfidf_meta.get("stop_words", [])),
                token_pattern=tfidf_meta.get("token_pattern", r"(?u)\b\w\w+\b"),
                data=csr_data["data"],
                indices=csr_data["indices"],
                indptr=csr_data["indptr"],
                shape=tuple(int(x) for x in csr_data["shape"]),
            )

        with np.load(settings.SEMANTIC_EMBEDDINGS_FP16_PATH, allow_pickle=False) as emb_data:
            self.semantic_embeddings = emb_data["embeddings"].astype(np.float32)

        self._finalize_indices("lite")

    def _load_legacy_artifacts(self) -> None:
        import joblib
        from scipy.sparse import load_npz

        vec_path = settings.TFIDF_VECTORIZER_PATH
        mat_path = settings.TFIDF_MATRIX_PATH
        emb_path = settings.SEMANTIC_EMBEDDINGS_PATH
        cat_path = settings.CATALOG_PATH

        for path, name in [
            (vec_path, "TF-IDF vectorizer"),
            (mat_path, "TF-IDF matrix"),
            (emb_path, "Semantic embeddings"),
            (cat_path, "Paper catalog"),
        ]:
            if not path.exists():
                raise FileNotFoundError(
                    f"Required artifact '{name}' not found at {path}. "
                    "Run 'python backend/build_index.py' to generate artifacts."
                )

        logger.info("Loading legacy paper catalog from %s...", cat_path)
        df = joblib.load(cat_path)
        if hasattr(df, "to_dict"):
            self.papers = df.to_dict(orient="records")
        else:
            self.papers = list(df)
        self.paper_ids = [str(r.get("arxiv_id", "")).strip() for r in self.papers]

        self.tfidf_vectorizer = joblib.load(vec_path)
        self.tfidf_matrix = load_npz(mat_path)

        with np.load(emb_path, allow_pickle=True) as data:
            self.semantic_embeddings = data["embeddings"].astype(np.float32)

        self._finalize_indices("legacy")

    def _finalize_indices(self, mode: str) -> None:
        n_papers = len(self.papers) if self.papers is not None else 0
        if self.semantic_embeddings is None or self.semantic_embeddings.shape[0] != n_papers:
            raise ValueError("Semantic embeddings count does not match paper catalog.")
        if mode == "lite" and self.lite_tfidf is not None and self.lite_tfidf.n_docs != n_papers:
            raise ValueError("TF-IDF matrix rows do not match paper catalog.")
        if mode == "legacy" and self.tfidf_matrix is not None and self.tfidf_matrix.shape[0] != n_papers:
            raise ValueError("TF-IDF matrix rows do not match paper catalog.")

        self.id_to_index = {normalize_arxiv_id(pid): idx for idx, pid in enumerate(self.paper_ids)}

        self.domain_to_indices = {}
        for idx, row in enumerate(self.papers):
            tags = row.get("domain_tags", [])
            if isinstance(tags, str):
                tags = [t.strip() for t in tags.split(";") if t.strip()]
            for tag in tags:
                self.domain_to_indices.setdefault(tag, []).append(idx)

        self.artifact_mode = mode
        self.is_ready = True
        logger.info("JournalLab Retriever initialized (%s mode) with %d papers.", mode, n_papers)

    def _encode_via_hf_api(self, text: str) -> Optional[np.ndarray]:
        token = settings.HF_TOKEN
        if not token:
            return None
        url = (
            f"https://router.huggingface.co/hf-inference/models/"
            f"{settings.EMBEDDING_MODEL_NAME}/pipeline/feature-extraction"
        )
        try:
            resp = requests.post(
                url,
                headers={"Authorization": f"Bearer {token}"},
                json={"inputs": [text]},
                timeout=6,
            )
            if resp.status_code != 200:
                logger.warning("HF Inference API returned %s; falling back to semantic expansion.", resp.status_code)
                return None
            payload = resp.json()
            vec = np.asarray(payload[0] if isinstance(payload[0], list) and isinstance(payload[0][0], (int, float)) else payload[0][0], dtype=np.float32)
            if vec.shape[0] != self.semantic_embeddings.shape[1]:
                return None
            norm = float(np.linalg.norm(vec))
            return vec / norm if norm > 1e-8 else None
        except Exception as exc:
            logger.warning("HF Inference API request failed (%s); falling back to semantic expansion.", exc)
            return None

    def _encode_via_local_model(self, text: str) -> Optional[np.ndarray]:
        if not settings.USE_LOCAL_ENCODER:
            return None
        try:
            if self.encoder is None:
                from sentence_transformers import SentenceTransformer
                logger.info("Lazy-loading local SentenceTransformer: %s...", settings.EMBEDDING_MODEL_NAME)
                self.encoder = SentenceTransformer(settings.EMBEDDING_MODEL_NAME)
            emb = self.encoder.encode(
                [text],
                convert_to_numpy=True,
                normalize_embeddings=True,
                show_progress_bar=False,
            )[0].astype(np.float32)
            return emb
        except Exception as exc:
            logger.warning("Local encoder unavailable (%s); using lightweight semantic expansion.", exc)
            return None

    def _compute_lexical_scores(self, search_query: str) -> np.ndarray:
        if self.lite_tfidf is not None:
            return self.lite_tfidf.score_query(search_query)
        q_tfidf = self.tfidf_vectorizer.transform([search_query])
        return (q_tfidf @ self.tfidf_matrix.T).toarray().ravel().astype(np.float32)

    def _compute_semantic_scores(
        self,
        search_query: str,
        lexical_scores: np.ndarray,
        eligible: np.ndarray,
        source_paper_idx: Optional[int] = None,
    ) -> Tuple[np.ndarray, str]:
        """
        Compute semantic similarity across the precomputed 384-d MiniLM corpus embeddings.
        Returns (scores, semantic_mode).
        """
        # 1. Exact precomputed embedding when querying by an in-catalog arXiv ID
        if source_paper_idx is not None:
            q_vec = self.semantic_embeddings[source_paper_idx]
            return self.semantic_embeddings @ q_vec, "exact_precomputed_minilm"

        # 2. Optional exact live encoding via Hugging Face Router API (if HF_TOKEN set)
        hf_vec = self._encode_via_hf_api(search_query)
        if hf_vec is not None:
            return self.semantic_embeddings @ hf_vec, "hf_inference_minilm"

        # 3. Optional local SentenceTransformer (only if USE_LOCAL_ENCODER=1)
        local_vec = self._encode_via_local_model(search_query)
        if local_vec is not None:
            return self.semantic_embeddings @ local_vec, "local_minilm"

        # 4. Zero-dependency Pseudo-Relevance Feedback (Rocchio centroid in 384-d MiniLM space)
        lex_elig = lexical_scores[eligible]
        if len(lex_elig) > 0 and float(np.max(lex_elig)) > 0.0:
            k = min(8, len(lex_elig))
            top_local = np.argpartition(-lex_elig, k - 1)[:k]
            top_indices = eligible[top_local]
            weights = np.maximum(lexical_scores[top_indices], 0.0)
            w_sum = float(np.sum(weights))
            if w_sum > 1e-8:
                weights = (weights / w_sum).astype(np.float32)
                centroid = weights @ self.semantic_embeddings[top_indices]
                c_norm = float(np.linalg.norm(centroid))
                if c_norm > 1e-8:
                    centroid /= c_norm
                    return self.semantic_embeddings @ centroid, "minilm_semantic_expansion"

        return np.zeros(len(self.papers), dtype=np.float32), "lexical_only"

    def get_supported_domains(self) -> List[str]:
        """Return list of distinct supported domains."""
        if not self.is_ready or self.papers is None:
            return [AUTO_DOMAIN, ALL_DOMAINS] + sorted(set(CATEGORY_TO_DOMAIN.values()))
        unique_domains = sorted({
            d for row in self.papers
            for d in (row.get("domain_tags") or [])
            if d != OTHER_DOMAIN
        })
        return [AUTO_DOMAIN, ALL_DOMAINS] + unique_domains + [OTHER_DOMAIN]

    def get_paper(self, arxiv_id: str) -> Optional[PaperMetadata]:
        """Fetch a single paper by its arXiv ID, with live fallback to arXiv API."""
        if not self.is_ready or self.papers is None:
            return None
        norm_id = normalize_arxiv_id(arxiv_id)
        idx = self.id_to_index.get(norm_id)
        if idx is not None:
            return self._row_to_metadata(self.papers[idx])
        live_data = fetch_arxiv_paper_live(norm_id)
        if live_data is not None:
            return self._row_to_metadata(live_data)
        return None

    def search(
        self,
        query: str,
        domain: str = AUTO_DOMAIN,
        top_k: int = 10,
        rrf_k: int = 60,
    ) -> Dict[str, Any]:
        """
        Execute hybrid search:
        1. Parse input (natural language topic vs. arXiv ID / URL)
        2. Resolve domain constraints
        3. Compute lexical (TF-IDF) & dense semantic cosine similarities
        4. Fuse ranks with Reciprocal Rank Fusion (k=60)
        5. Exclude seed paper if searching by ID
        """
        if not self.is_ready or self.papers is None:
            raise RuntimeError("Retriever artifacts are not loaded. Server is not ready.")

        user_input = str(query).strip()
        if not user_input:
            raise ValueError("Query cannot be empty.")

        n = len(self.papers)
        source_paper_row = None
        source_paper_idx: Optional[int] = None
        is_arxiv_id = False

        # Check if query matches an arXiv ID pattern
        id_match = re.search(r"\d{4}\.\d{4,5}(?:v\d+)?", user_input)
        if id_match:
            candidate_id = normalize_arxiv_id(id_match.group(0))
            idx = self.id_to_index.get(candidate_id)
            if idx is not None:
                source_paper_row = self.papers[idx]
                source_paper_idx = idx
                is_arxiv_id = True
                search_query = f"{source_paper_row['title']}. {source_paper_row['abstract']}"
            else:
                live_meta = fetch_arxiv_paper_live(candidate_id)
                if live_meta is not None:
                    source_paper_row = live_meta
                    is_arxiv_id = True
                    search_query = f"{live_meta['title']}. {live_meta['abstract']}"
                elif user_input.lower().startswith(("arxiv:", "http")) or user_input == id_match.group(0):
                    raise ValueError(f"Paper arXiv ID '{candidate_id}' could not be found locally or via arXiv API.")
                else:
                    search_query = user_input
        else:
            search_query = user_input

        # Domain candidate filtering
        if domain == AUTO_DOMAIN and source_paper_row is not None:
            source_domains = set(source_paper_row.get("domain_tags", []))
            eligible = np.array([
                i for i, row in enumerate(self.papers)
                if source_domains.intersection(row.get("domain_tags", []))
            ], dtype=int)
            if len(eligible) == 0:
                eligible = np.arange(n)
        elif domain in (AUTO_DOMAIN, ALL_DOMAINS):
            eligible = np.arange(n)
        else:
            eligible = np.asarray(self.domain_to_indices.get(domain, []), dtype=int)

        if len(eligible) == 0:
            raise ValueError(f"No papers available in selected domain: '{domain}'.")

        # 1. Lexical retrieval (TF-IDF cosine similarity)
        lexical_scores = self._compute_lexical_scores(search_query)

        # 2. Semantic retrieval (384-d MiniLM embedding space)
        semantic_scores, semantic_mode = self._compute_semantic_scores(
            search_query=search_query,
            lexical_scores=lexical_scores,
            eligible=eligible,
            source_paper_idx=source_paper_idx,
        )

        # 3. Reciprocal Rank Fusion within eligible pool
        lex_order = eligible[np.argsort(-lexical_scores[eligible], kind="stable")]
        sem_order = eligible[np.argsort(-semantic_scores[eligible], kind="stable")]

        lex_rank = np.zeros(n, dtype=np.int32)
        sem_rank = np.zeros(n, dtype=np.int32)
        lex_rank[lex_order] = np.arange(1, len(eligible) + 1)
        sem_rank[sem_order] = np.arange(1, len(eligible) + 1)

        rrf_scores = np.full(n, -np.inf, dtype=np.float64)
        if semantic_mode == "lexical_only":
            rrf_scores[eligible] = 1.0 / (rrf_k + lex_rank[eligible])
        else:
            rrf_scores[eligible] = (
                1.0 / (rrf_k + lex_rank[eligible])
                + 1.0 / (rrf_k + sem_rank[eligible])
            )

        # Exclude source paper if querying by arXiv ID
        if source_paper_row is not None:
            source_idx = self.id_to_index.get(normalize_arxiv_id(source_paper_row["arxiv_id"]))
            if source_idx is not None:
                rrf_scores[source_idx] = -np.inf

        # Rank candidates
        ranked = eligible[np.argsort(-rrf_scores[eligible], kind="stable")]
        ranked = [i for i in ranked if np.isfinite(rrf_scores[i])][:top_k]

        results: List[PaperMetadata] = []
        for rank_num, idx in enumerate(ranked, start=1):
            row = self.papers[idx]
            paper_meta = self._row_to_metadata(
                row,
                rank=rank_num,
                rrf_score=round(float(rrf_scores[idx]), 6),
                tfidf_score=round(float(lexical_scores[idx]), 4),
                semantic_score=round(float(semantic_scores[idx]), 4),
            )
            results.append(paper_meta)

        seed_paper_meta = self._row_to_metadata(source_paper_row) if source_paper_row is not None else None

        return {
            "query": user_input,
            "domain": domain,
            "is_arxiv_id_query": is_arxiv_id,
            "seed_paper": seed_paper_meta,
            "total_results": len(results),
            "results": results,
            "retrieval_mode": semantic_mode,
        }

    def _row_to_metadata(
        self,
        row: Any,
        rank: Optional[int] = None,
        rrf_score: Optional[float] = None,
        tfidf_score: Optional[float] = None,
        semantic_score: Optional[float] = None,
    ) -> PaperMetadata:
        """Convert a catalog row dict to a PaperMetadata model."""
        def safe_str(val: Any) -> Optional[str]:
            if _is_nan(val) or str(val).strip() in ("", "nan", "None"):
                return None
            return str(val).strip()

        def safe_int(val: Any) -> Optional[int]:
            try:
                if not _is_nan(val) and str(val).strip() not in ("", "nan"):
                    return int(float(val))
            except (ValueError, TypeError):
                pass
            return None

        arxiv_id = str(row.get("arxiv_id", "")).strip()
        tags = row.get("domain_tags", [])
        if isinstance(tags, str):
            tags = [t.strip() for t in tags.split(";") if t.strip()]
        elif not isinstance(tags, list):
            tags = list(tags) if tags is not None else []

        return PaperMetadata(
            arxiv_id=arxiv_id,
            title=str(row.get("title", "")).strip(),
            abstract=str(row.get("abstract", "")).strip(),
            authors=safe_str(row.get("authors")),
            categories=safe_str(row.get("categories")),
            primary_category=safe_str(row.get("primary_category")),
            publication_year=safe_int(row.get("publication_year")),
            doi=safe_str(row.get("doi")),
            url=safe_str(row.get("url")) or f"https://arxiv.org/abs/{arxiv_id}",
            pdf_url=safe_str(row.get("pdf_url")) or f"https://arxiv.org/pdf/{arxiv_id}",
            citation_count=safe_int(row.get("s2_citation_count")),
            venue=safe_str(row.get("s2_venue")),
            domain_tags=[str(t) for t in tags],
            rank=rank,
            rrf_score=rrf_score,
            tfidf_score=tfidf_score,
            semantic_score=semantic_score,
        )


# Global singleton instance
retriever = JournalLabRetriever()
