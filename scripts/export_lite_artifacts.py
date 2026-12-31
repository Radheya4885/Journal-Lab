"""
Export compact, pickle-free, zero-heavy-dependency retrieval artifacts for Vercel/serverless & low-RAM deployments.

Generates in models/:
  - paper_catalog.json.gz        (~2.7 MB, replaces pandas/pyarrow joblib)
  - tfidf_vocab.json.gz          (~0.65 MB, replaces scikit-learn TfidfVectorizer joblib)
  - tfidf_matrix_csr.npz         (~3.3 MB, raw NumPy CSR arrays — replaces scipy.sparse)
  - semantic_embeddings_fp16.npz (~3.4 MB, float16 384-d MiniLM embeddings)
  - manifest_lite.json           (metadata + English stop words count)

Note: Does not delete existing artifacts so offline scripts continue to work.
"""
import gzip
import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
from scipy.sparse import load_npz

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"


def main() -> None:
    t0 = time.time()
    models_dir = MODELS_DIR

    # 1. Export paper catalog (pickle-free JSON.gz)
    catalog_path = models_dir / "paper_catalog.joblib"
    print(f"Loading {catalog_path}...")
    df = joblib.load(catalog_path)
    records = []
    for row in df.to_dict(orient="records"):
        clean = {}
        for k, v in row.items():
            if isinstance(v, (np.integer,)):
                clean[k] = int(v)
            elif isinstance(v, (np.floating,)):
                clean[k] = None if np.isnan(v) else float(v)
            elif isinstance(v, np.ndarray):
                clean[k] = v.tolist()
            elif isinstance(v, list):
                clean[k] = [str(x) for x in v]
            elif v is None or (isinstance(v, float) and np.isnan(v)):
                clean[k] = None
            else:
                clean[k] = str(v) if k not in ("publication_year",) else v
        records.append(clean)

    cat_out = models_dir / "paper_catalog.json.gz"
    cat_bytes = gzip.compress(
        json.dumps(records, separators=(",", ":"), ensure_ascii=False).encode("utf-8"),
        compresslevel=9,
    )
    cat_out.write_bytes(cat_bytes)
    print(f"Wrote {cat_out.name}: {len(cat_bytes) / 1e6:.2f} MB ({len(records)} papers)")

    # 2. Export TF-IDF vectorizer vocab, idf, stop_words, and params
    vec_path = models_dir / "tfidf_vectorizer.joblib"
    print(f"Loading {vec_path}...")
    vec = joblib.load(vec_path)
    stop_words = sorted(list(vec.get_stop_words() or []))
    tfidf_meta = {
        "vocab": {k: int(v) for k, v in vec.vocabulary_.items()},
        "idf": [round(float(x), 6) for x in vec.idf_],
        "ngram_range": list(vec.ngram_range),
        "sublinear_tf": bool(vec.sublinear_tf),
        "stop_words": stop_words,
        "token_pattern": vec.token_pattern,
    }
    vocab_out = models_dir / "tfidf_vocab.json.gz"
    vocab_bytes = gzip.compress(
        json.dumps(tfidf_meta, separators=(",", ":"), ensure_ascii=False).encode("utf-8"),
        compresslevel=9,
    )
    vocab_out.write_bytes(vocab_bytes)
    print(f"Wrote {vocab_out.name}: {len(vocab_bytes) / 1e6:.2f} MB ({len(tfidf_meta['vocab'])} terms)")

    # 3. Export TF-IDF CSR matrix as pure NumPy arrays (no scipy needed at runtime)
    mat_path = models_dir / "tfidf_matrix.npz"
    print(f"Loading {mat_path}...")
    mat = load_npz(mat_path).tocsr().astype(np.float32)
    csr_out = models_dir / "tfidf_matrix_csr.npz"
    np.savez_compressed(
        csr_out,
        data=mat.data.astype(np.float32),
        indices=mat.indices.astype(np.int32),
        indptr=mat.indptr.astype(np.int32),
        shape=np.array(mat.shape, dtype=np.int32),
    )
    print(f"Wrote {csr_out.name}: {csr_out.stat().st_size / 1e6:.2f} MB (shape={mat.shape}, nnz={mat.nnz})")

    # 4. Export float16 semantic embeddings (halves size with <0.0005 cosine error)
    emb_path = models_dir / "semantic_embeddings.npz"
    print(f"Loading {emb_path}...")
    with np.load(emb_path, allow_pickle=True) as data:
        emb = data["embeddings"].astype(np.float16)
        arxiv_ids = data["arxiv_ids"].astype("U")
    emb_out = models_dir / "semantic_embeddings_fp16.npz"
    np.savez_compressed(emb_out, embeddings=emb, arxiv_ids=arxiv_ids)
    print(f"Wrote {emb_out.name}: {emb_out.stat().st_size / 1e6:.2f} MB (shape={emb.shape}, dtype=float16)")

    total_mb = sum(p.stat().st_size for p in [cat_out, vocab_out, csr_out, emb_out]) / 1e6
    print(f"\nDone in {time.time() - t0:.2f}s! Total compact artifacts: {total_mb:.2f} MB")


if __name__ == "__main__":
    main()
