import os
from pathlib import Path
from dotenv import load_dotenv
from pydantic_settings import BaseSettings, SettingsConfigDict

# Root directory of the repository (parent of backend)
BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

IS_VERCEL = bool(os.getenv("VERCEL"))


class Settings(BaseSettings):
    PROJECT_NAME: str = "JournalLab"
    VERSION: str = "1.0.0"
    API_PREFIX: str = "/api"
    BASE_DIR: Path = BASE_DIR
    IS_VERCEL: bool = IS_VERCEL

    # Data and artifact paths
    DATA_PATH: Path = BASE_DIR / "data" / "arxiv_papers_enriched_semantic_scholar_v1.csv"
    MODELS_DIR: Path = BASE_DIR / "models"
    FIGURES_DIR: Path = BASE_DIR / "data" / "paper_figures"
    CACHE_FIGURES_DIR: Path = Path("/tmp/journallab_paper_figures") if IS_VERCEL else (BASE_DIR / "data" / "paper_figures")

    # Compact pickle-free artifact filenames in models/ (primary for Vercel & low-RAM hosts)
    CATALOG_LITE_PATH: Path = MODELS_DIR / "paper_catalog.json.gz"
    TFIDF_VOCAB_LITE_PATH: Path = MODELS_DIR / "tfidf_vocab.json.gz"
    TFIDF_CSR_LITE_PATH: Path = MODELS_DIR / "tfidf_matrix_csr.npz"
    SEMANTIC_EMBEDDINGS_FP16_PATH: Path = MODELS_DIR / "semantic_embeddings_fp16.npz"

    # Legacy artifact filenames in models/ (used by offline build_index.py & fallbacks)
    TFIDF_VECTORIZER_PATH: Path = MODELS_DIR / "tfidf_vectorizer.joblib"
    TFIDF_MATRIX_PATH: Path = MODELS_DIR / "tfidf_matrix.npz"
    SEMANTIC_EMBEDDINGS_PATH: Path = MODELS_DIR / "semantic_embeddings.npz"
    CATALOG_PATH: Path = MODELS_DIR / "paper_catalog.joblib"
    MANIFEST_PATH: Path = MODELS_DIR / "manifest.json"

    # ML & Retrieval hyperparameters
    EMBEDDING_MODEL_NAME: str = "sentence-transformers/all-MiniLM-L6-v2"
    RRF_K: int = 60
    TFIDF_MAX_FEATURES: int = 150_000

    # Semantic encoding strategy:
    # - Defaults to zero-RAM-overhead mode (exact precomputed embeddings for arXiv IDs,
    #   HF Inference API if HF_TOKEN is set, or Pseudo-Relevance Feedback in MiniLM space).
    # - Set USE_LOCAL_ENCODER=1 only on high-RAM machines with PyTorch & sentence-transformers.
    USE_LOCAL_ENCODER: bool = os.getenv("USE_LOCAL_ENCODER", "0").lower() in ("1", "true", "yes")
    HF_TOKEN: str = os.getenv("HF_TOKEN", "")

    # Optional Groq LLM integration
    GROQ_API_KEY: str = os.getenv("GROQ_API_KEY", "")
    GROQ_RAG_MODEL: str = os.getenv("GROQ_RAG_MODEL", "qwen/qwen3.8-27b")
    GROQ_VISION_MODEL: str = os.getenv("GROQ_VISION_MODEL", "qwen/qwen3.8-27b")

    # Optional OpenAlex API key (anonymous free tier works with no key; key boosts daily quota)
    OPENALEX_API_KEY: str = os.getenv("OPENALEX_API_KEY", "")

    # Optional ElevenLabs TTS integration for Lucia voice replies
    ELEVENLABS_API_KEY: str = os.getenv("ELEVENLABS_API_KEY", "")
    ELEVENLABS_VOICE_ID: str = os.getenv("ELEVENLABS_VOICE_ID", "EXAVITQu4vr4xnSDxMaL")  # Sarah (warm female voice)
    ELEVENLABS_MODEL_ID: str = os.getenv("ELEVENLABS_MODEL_ID", "eleven_flash_v2_5")

    # Optional full web search keys for Lucia (free Wikipedia + DuckDuckGo Instant Answer work with no key)
    SERPER_API_KEY: str = os.getenv("SERPER_API_KEY", "")
    TAVILY_API_KEY: str = os.getenv("TAVILY_API_KEY", "")

    model_config = SettingsConfigDict(
        env_file=BASE_DIR / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


settings = Settings()
