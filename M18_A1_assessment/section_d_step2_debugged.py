# Section D - Step 2: Human-Debugged & Hardened Version
import re


def sentence_aware_chunks(text: str) -> list:
    """FIX 1: Split on sentence boundaries instead of slicing mid-word."""
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s.strip()]
    return sentences if sentences else [text.strip()]


def run_debugged_rag(scripted_queries: list = None):
    with open("refund_policy.txt", "r", encoding="utf-8") as f:
        raw_text = f.read().strip()

    chunks = sentence_aware_chunks(raw_text)
    it = iter(scripted_queries) if scripted_queries is not None else None

    print(f"Loaded {len(chunks)} sentence-aware chunks from 'refund_policy.txt'.")
    while True:
        if it is not None:
            q = next(it)
            print(f"\nAsk: {repr(q)}")
        else:
            q = input("\nAsk: ")

        # FIX 3: Strip whitespace and lowercase before checking 'quit'
        if q.strip().lower() == "quit":
            print("Exiting cleanly. Goodbye!")
            break
        if not q.strip():
            print("[Error] Question cannot be empty.")
            continue

        # FIX 2: Guard k against index size when fewer than 2 chunks exist
        k = min(2, len(chunks))
        retrieved = chunks[:k]
        ctx_str = "\n".join(f"[{i}] {c}" for i, c in enumerate(retrieved, start=1))

        # FIX 4: Explicit grounding rule forbidding outside knowledge
        prompt = (
            "System: Answer ONLY using the context blocks below. "
            "If the answer is not present, say 'I don't know'.\n"
            f"Context:\n{ctx_str}\n"
            f"Question: {q.strip()}\nAnswer:"
        )
        print("--- Retrieved Chunks ---")
        for i, c in enumerate(retrieved, start=1):
            print(f"  [{i}] {c}")
        print("--- Assembled Prompt ---")
        print(prompt)
        print("Simulated Answer: Full refunds apply to missing items reported within 24 hours.")


if __name__ == "__main__":
    run_debugged_rag(["What is the refund policy for missing items?", "  quit  "])
