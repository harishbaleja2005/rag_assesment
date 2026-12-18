# Section B - Task 4: RAG-Powered Food Delivery Policy Q&A Pipeline
import numpy as np

POLICY_TEXT = (
    "Welcome to SwiftBite Food Delivery Platform official customer policy document. "
    "All standard orders placed within city service zones have an expected delivery window of 30 to 45 minutes "
    "from the time the restaurant confirms preparation. During peak dinner hours from 7:30 PM to 9:30 PM or heavy "
    "monsoon rain, delivery windows may extend by up to 20 additional minutes, and live tracking updates appear in the app. "
    "Customers who wish to cancel an order may do so free of charge within 120 seconds of placing the order, provided "
    "the restaurant has not yet begun cooking. Once kitchen preparation has started, cancellations incur a 50 percent "
    "food-preparation deduction, and orders already picked up by a delivery partner are non-cancellable unless delayed "
    "beyond 60 minutes past the promised arrival time. "
    "For refund rules regarding missing items, customers must report the missing dish through the Help menu within "
    "24 hours of delivery and attach a clear photo of the receipt and opened bag. Verified missing items qualify for a "
    "100 percent refund of the item value plus proportionate taxes, credited back to the original payment method within "
    "5 to 7 business days or instantaneously to the SwiftBite Wallet. "
    "Wrong items delivered are eligible for a full refund or priority redelivery within 30 minutes at zero extra delivery fee. "
    "For cold or damaged food complaints, our support team verifies rider transit time and tamper-evident seal status; "
    "approved cases receive a 25 to 50 percent partial refund or goodwill voucher redeemable on the next order. "
    "Cash-on-delivery refunds are always credited to the customer's SwiftBite Wallet or via verified UPI ID."
)


def chunk_text(text: str, chunk_size: int = 100, overlap: int = 20) -> list:
    words = text.split()
    stride = chunk_size - overlap
    chunks = []
    start = 0
    while start < len(words):
        end = start + chunk_size
        chunks.append(" ".join(words[start:end]))
        if end >= len(words):
            break
        start += stride
    return chunks


chunks = chunk_text(POLICY_TEXT, chunk_size=100, overlap=20)

try:
    from sentence_transformers import SentenceTransformer
    _model = SentenceTransformer("all-MiniLM-L6-v2", local_files_only=True)
    def embed(texts):
        return _model.encode(texts, normalize_embeddings=True).astype("float32")
except Exception:
    from sklearn.feature_extraction.text import TfidfVectorizer
    _v = TfidfVectorizer(ngram_range=(1, 2), stop_words="english").fit(chunks)
    def embed(texts):
        X = _v.transform(texts).toarray().astype("float32")
        return (X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)).astype("float32")

chunk_embs = np.asarray(embed(chunks), dtype="float32")

try:
    import faiss
    _idx = faiss.IndexFlatL2(chunk_embs.shape[1])
    _idx.add(chunk_embs)
    def _search_l2(q_emb, k):
        D, I = _idx.search(q_emb.reshape(1, -1).astype("float32"), k)
        return I[0].tolist()
except ImportError:
    def _search_l2(q_emb, k):
        dists = np.sum((chunk_embs - q_emb) ** 2, axis=1)
        return np.argsort(dists)[:k].tolist()


def retrieve(query: str, k: int = 3) -> list:
    k = min(k, len(chunks))
    q_emb = np.asarray(embed([query]), dtype="float32")[0]
    idxs = _search_l2(q_emb, k)
    return [chunks[i] for i in idxs]


def build_rag_prompt(query: str, retrieved_chunks: list) -> str:
    numbered_ctx = "\n".join(
        f"[{i}] {ch}" for i, ch in enumerate(retrieved_chunks, start=1)
    )
    return (
        "System: You are a factual SwiftBite food delivery policy assistant.\n\n"
        f"Retrieved Context:\n{numbered_ctx}\n\n"
        f"User Question: {query}\n\n"
        "Instruction: Answer ONLY using the provided context above. "
        "If the answer is not present in the context, reply exactly: 'I don't know'."
    )


if __name__ == "__main__":
    print("=" * 72)
    print("SECTION B - TASK 4: RAG-POWERED POLICY Q&A PIPELINE")
    print("=" * 72)
    print(f"Policy word count: {len(POLICY_TEXT.split())} | Total chunks (100w, 20w overlap): {len(chunks)}\n")

    query = "What is the refund policy for missing items?"
    top_chunks = retrieve(query, k=3)
    print("--- RETRIEVED CHUNKS (top k=3) ---")
    for i, c in enumerate(top_chunks, start=1):
        print(f"Chunk {i}: {c}\n")

    assembled_prompt = build_rag_prompt(query, top_chunks)
    print("--- ASSEMBLED RAG PROMPT ---")
    print(assembled_prompt)

    simulated_answer = (
        "For missing items, report the issue via the Help menu within 24 hours of delivery with a photo "
        "of the receipt and opened bag. Verified cases receive a 100% refund of the item value plus taxes "
        "to the original payment method within 5 to 7 business days (or instantly to SwiftBite Wallet)."
    )
    print("\n--- SIMULATED ANSWER ---")
    print(simulated_answer)
