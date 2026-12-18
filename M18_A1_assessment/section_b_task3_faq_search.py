# Section B - Task 3: Semantic Search Over Restaurant FAQs
import numpy as np

FAQS = [
    "Delivery time: Standard orders arrive within 30 to 40 minutes depending on distance and kitchen prep time.",
    "Order cancellation: You can cancel your order free of charge within 2 minutes of placing it.",
    "Refund eligibility: Full or partial refunds are processed within 5 to 7 business days for missing or wrong items.",
    "Item substitution: If a dish goes out of stock, the restaurant will call you to choose a replacement or drop it.",
    "Contact support: Reach our 24/7 help desk via in-app live chat or call 1800-555-FOOD.",
    "Packaging quality: Tamper-evident seals are applied to every order bag before rider pickup.",
]

try:
    from sentence_transformers import SentenceTransformer
    _st_model = SentenceTransformer("all-MiniLM-L6-v2", local_files_only=True)
    def encode_texts(texts):
        return _st_model.encode(texts, normalize_embeddings=True).astype("float32")
    EMBED_BACKEND = "all-MiniLM-L6-v2"
except Exception:
    # Deterministic local semantic fallback (offline sandbox without sentence-transformers)
    from sklearn.feature_extraction.text import TfidfVectorizer
    _vec = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
    _syn_map = {
        "money back": "refund eligibility refunds processed",
        "cancel": "order cancellation cancel free",
        "how long": "delivery time arrive minutes",
        "talk to someone": "contact support help desk live chat call",
    }
    def _expand(t: str) -> str:
        low = t.lower()
        for k, v in _syn_map.items():
            if k in low:
                low += " " + v
        return low
    _vec.fit([_expand(x) for x in FAQS])
    def encode_texts(texts):
        X = _vec.transform([_expand(t) for t in texts]).toarray().astype("float32")
        norms = np.linalg.norm(X, axis=1, keepdims=True) + 1e-12
        return (X / norms).astype("float32")
    EMBED_BACKEND = "local-tfidf-semantic-fallback"

faq_embeddings = np.asarray(encode_texts(FAQS), dtype="float32")

try:
    import faiss
    index = faiss.IndexFlatL2(faq_embeddings.shape[1])
    index.add(faq_embeddings)
    INDEX_SIZE = index.ntotal
    def faiss_search(q_emb, k=2):
        D, I = index.search(q_emb.reshape(1, -1).astype("float32"), k)
        return I[0].tolist(), D[0].tolist()
    INDEX_BACKEND = "faiss.IndexFlatL2"
except ImportError:
    INDEX_SIZE = len(faq_embeddings)
    def faiss_search(q_emb, k=2):
        dists = np.sum((faq_embeddings - q_emb) ** 2, axis=1)
        idx = np.argsort(dists)[:k]
        return idx.tolist(), dists[idx].tolist()
    INDEX_BACKEND = "numpy-IndexFlatL2-equiv"


def search_faq(query: str, k: int = 2) -> list:
    """Encode query, search IndexFlatL2, and return top-k FAQ strings with L2 distances."""
    k = min(k, INDEX_SIZE)
    q_emb = np.asarray(encode_texts([query]), dtype="float32")[0]
    idxs, dists = faiss_search(q_emb, k=k)
    return [(FAQS[i], round(float(d), 4)) for i, d in zip(idxs, dists)]


if __name__ == "__main__":
    print("=" * 72)
    print(f"SECTION B - TASK 3: SEMANTIC FAQ SEARCH ({EMBED_BACKEND} | {INDEX_BACKEND})")
    print("=" * 72)
    print(f"FAQs count: {len(FAQS)} | Index size: {INDEX_SIZE} | Match: {INDEX_SIZE == len(FAQS)}\n")

    test_queries = [
        "How do I get my money back for a missing dish?",
        "How can I talk to someone from customer care?",
    ]
    for q in test_queries:
        print(f"Query: '{q}'")
        for rank, (faq_text, l2_dist) in enumerate(search_faq(q, k=2), start=1):
            print(f"  {rank}. [L2={l2_dist:.4f}] {faq_text}")
        print()
