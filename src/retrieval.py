"""Part B: Chunking, vectorization, retrieval engines, and GDPR checklist."""

from typing import List, Dict, Any

import faiss
import numpy as np
from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

GDPR_RIGHTS = {
    "Right to access": ["access your data", "request a copy", "obtain a copy"],
    "Right to deletion": ["delete", "erasure", "remove your data"],
    "Right to rectification": ["correct", "rectify", "update your data"],
    "Right to portability": ["portability", "transfer your data", "export"],
    "Right to object": ["object to", "opt out", "withdraw consent"],
}

TEST_QUESTIONS = [
    ("What data does the policy collect?", "collect"),
    ("Does it share data with third parties?", "share"),
    ("How long is data retained?", "retain"),
    ("What are my privacy rights?", "right"),
    ("Does it use cookies?", "cookie"),
]


def create_chunks(text: str, chunk_size: int = 800, overlap: int = 100) -> List[Dict[str, Any]]:
    """Split text into overlapping fixed-size chunks."""
    chunks = []
    chunk_id = 0
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunk_text = text[start:end]
        if chunk_text.strip():
            chunks.append({"chunk_id": chunk_id, "text": chunk_text.strip()})
            chunk_id += 1
        start = end - overlap
    return chunks


def build_indexes(chunk_texts: List[str], embedding_model) -> Dict[str, Any]:
    """Build all retrieval indexes for a given document's chunks.

    Returns a dict that can be stored in session_state:
    {
        "chunk_texts": [...],
        "chunk_embeddings": np.ndarray,
        "faiss_index": faiss.Index,
        "tfidf_vec": TfidfVectorizer,
        "tfidf_matrix": sparse matrix,
        "bm25": BM25Okapi,
    }
    """
    data: Dict[str, Any] = {"chunk_texts": chunk_texts}

    # Dense embeddings + FAISS
    chunk_embeddings = embedding_model.encode(
        chunk_texts, convert_to_numpy=True, show_progress_bar=False
    ).astype("float32")
    faiss.normalize_L2(chunk_embeddings)
    dimension = chunk_embeddings.shape[1]
    index = faiss.IndexFlatIP(dimension)
    index.add(chunk_embeddings)

    data["chunk_embeddings"] = chunk_embeddings
    data["faiss_index"] = index

    # TF-IDF
    tfidf_vec = TfidfVectorizer(stop_words="english")
    tfidf_matrix = tfidf_vec.fit_transform(chunk_texts)
    data["tfidf_vec"] = tfidf_vec
    data["tfidf_matrix"] = tfidf_matrix

    # BM25
    bm25 = BM25Okapi([t.lower().split() for t in chunk_texts])
    data["bm25"] = bm25

    return data


def retrieve_dense(question: str, index_data: Dict[str, Any], embedding_model, top_k: int = 3) -> List[Dict[str, Any]]:
    """Dense retriever: embeddings + FAISS inner product."""
    q = embedding_model.encode([question], convert_to_numpy=True).astype("float32")
    faiss.normalize_L2(q)
    scores, idx = index_data["faiss_index"].search(q, top_k)
    chunk_texts = index_data["chunk_texts"]
    return [
        {"chunk_id": int(i), "text": chunk_texts[int(i)], "score": float(s)}
        for s, i in zip(scores[0], idx[0])
    ]


def retrieve_tfidf(question: str, index_data: Dict[str, Any], top_k: int = 3) -> List[Dict[str, Any]]:
    """Classical retriever: TF-IDF + cosine similarity."""
    qv = index_data["tfidf_vec"].transform([question])
    sims = cosine_similarity(qv, index_data["tfidf_matrix"])[0]
    top = np.argsort(sims)[::-1][:top_k]
    chunk_texts = index_data["chunk_texts"]
    return [
        {"chunk_id": int(i), "text": chunk_texts[int(i)], "score": float(sims[i])}
        for i in top
    ]


def retrieve_hybrid(
    question: str, index_data: Dict[str, Any], embedding_model, top_k: int = 3, alpha: float = 0.5
) -> List[Dict[str, Any]]:
    """Hybrid retriever: BM25 keyword + dense scores combined."""
    chunk_embeddings = index_data["chunk_embeddings"]
    chunk_texts = index_data["chunk_texts"]
    bm25 = index_data["bm25"]

    # Dense scores
    q = embedding_model.encode([question], convert_to_numpy=True).astype("float32")
    faiss.normalize_L2(q)
    dense_scores = chunk_embeddings @ q[0]

    # BM25 scores (normalised)
    bm_scores = np.array(bm25.get_scores(question.lower().split()))
    bm_scores = bm_scores / (bm_scores.max() + 1e-9)

    # Normalise dense scores
    ds = (dense_scores - dense_scores.min()) / (np.ptp(dense_scores) + 1e-9)

    combined = alpha * ds + (1 - alpha) * bm_scores
    top = np.argsort(combined)[::-1][:top_k]
    return [
        {"chunk_id": int(i), "text": chunk_texts[int(i)], "score": float(combined[i])}
        for i in top
    ]


def gdpr_checklist(text: str) -> Dict[str, bool]:
    """Check GDPR rights coverage via keyword mapping."""
    text_low = text.lower()
    report = {}
    for right, keywords in GDPR_RIGHTS.items():
        report[right] = any(k in text_low for k in keywords)
    return report


def recall_at_k(index_data: Dict[str, Any], embedding_model, k: int = 3) -> Dict[str, float]:
    """Evaluate retrievers with Recall@k on the built-in test question set."""
    retrievers = {
        "TF-IDF": lambda q, tk: retrieve_tfidf(q, index_data, tk),
        "Embeddings": lambda q, tk: retrieve_dense(q, index_data, embedding_model, tk),
        "Hybrid": lambda q, tk: retrieve_hybrid(q, index_data, embedding_model, tk),
    }

    results = {}
    for name, retriever in retrievers.items():
        hits = 0
        for q, keyword in TEST_QUESTIONS:
            retrieved = retriever(q, k)
            if any(keyword.lower() in r["text"].lower() for r in retrieved):
                hits += 1
        results[name] = hits / len(TEST_QUESTIONS)
    return results
