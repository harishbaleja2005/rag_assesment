# Section C: Mini Capstone Project - Food Delivery Help Desk Chatbot
import datetime
import numpy as np

LONG_POLICY_TEXT = (
    "Section 1 - Delivery Windows and Delays. SwiftBite Food Delivery operates daily from 7:00 AM to 11:59 PM across "
    "partnered city zones. Standard orders arrive within 30 to 45 minutes from restaurant confirmation. During peak dinner "
    "hours from 7:30 PM to 9:30 PM or severe weather conditions, delivery windows may extend by 15 to 25 minutes. "
    "Customers can track riders in real time on the order map. If an order is delayed more than 45 minutes past the "
    "promised ETA without prior alert, the customer receives a Rs 75 late-delivery wallet credit automatically. "
    "Section 2 - Order Cancellation Rules. Customers may cancel any order free of charge within 2 minutes of checkout "
    "before the restaurant accepts and begins cooking. Once food preparation starts, cancellations are subject to a "
    "50 percent ingredient and kitchen fee. After a delivery partner picks up the sealed bag from the restaurant, orders "
    "cannot be cancelled except in cases of excessive delay exceeding 60 minutes or rider emergencies. Repeated abusive "
    "cancellations may temporarily disable Cash-on-Delivery eligibility for 30 calendar days. "
    "Section 3 - Refund Eligibility and Timelines. Missing items must be reported within 24 hours of delivery via the "
    "Help Center with photos of the opened bag and printed bill. Verified missing dishes receive a 100 percent refund of "
    "the item price plus GST. Wrong items delivered qualify for either a full refund or free priority replacement within "
    "30 minutes. Cold or spilled food disputes are evaluated using rider GPS transit logs and restaurant seal photos, "
    "typically qualifying for a 25 to 50 percent partial refund or goodwill voucher. Digital refunds settle to the original "
    "UPI or card account in 5 to 7 business days, whereas SwiftBite Wallet credits reflect instantaneously. "
    "Section 4 - Quality, Packaging, and Safety. Every partnered restaurant must apply tamper-evident adhesive seals to "
    "takeaway bags before handing orders to riders. If a customer notices a broken seal at handover, they should refuse "
    "acceptance and contact live support immediately for a full refund and incident audit. Allergy notes such as nut-free "
    "or Jain preparation requests are forwarded directly to the restaurant kitchen ticket. "
    "Section 5 - Customer Support Escalation. Our 24/7 support desk is accessible through live in-app chat, email at "
    "care@swiftbite.example, or toll-free phone 1800-555-FOOD. Unresolved disputes older than 48 hours are automatically "
    "escalated to a senior grievance officer for final settlement within 24 hours."
)

EXAMPLE_BANK = [
    ("My order was 45 minutes late past the promised time.", "Late Delivery"),
    ("I ordered Veg Biryani but got Paneer Fried Rice.", "Wrong Item"),
    ("The samosa plate and raita were missing from my bag.", "Missing Item"),
    ("The burger arrived crushed, cold, and completely soggy.", "Poor Quality"),
]

LOG_FILE = "session_log.txt"


def chunk_policy(text: str, size: int = 90, overlap: int = 20) -> list:
    words = text.split()
    stride = size - overlap
    out, i = [], 0
    while i < len(words):
        out.append(" ".join(words[i:i + size]))
        if i + size >= len(words):
            break
        i += stride
    return out


class HelpDeskCapstone:
    def __init__(self):
        self.chunks = chunk_policy(LONG_POLICY_TEXT, size=90, overlap=20)
        from sklearn.feature_extraction.text import TfidfVectorizer
        self.vec = TfidfVectorizer(ngram_range=(1, 2), stop_words="english").fit(self.chunks)
        self.chunk_embs = self._embed(self.chunks)
        self.policy_count = 0
        self.complaint_count = 0

    def _embed(self, texts: list) -> np.ndarray:
        X = self.vec.transform(texts).toarray().astype("float32")
        return (X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)).astype("float32")

    def retrieve_top3(self, query: str) -> list:
        q = self._embed([query])[0]
        dists = np.sum((self.chunk_embs - q) ** 2, axis=1)
        idx = np.argsort(dists)[:min(3, len(self.chunks))]
        return [self.chunks[i] for i in idx]

    def build_rag_prompt(self, query: str, ctx_chunks: list) -> str:
        ctx = "\n".join(f"[{i}] {c}" for i, c in enumerate(ctx_chunks, start=1))
        return (
            "System: Answer ONLY from the SwiftBite policy context below. Say 'I don't know' if missing.\n"
            f"Context:\n{ctx}\nQuestion: {query}\nAnswer:"
        )

    def classify_complaint(self, complaint: str) -> tuple:
        lines = ["Classify complaint into ['Late Delivery', 'Wrong Item', 'Missing Item', 'Poor Quality']:"]
        for t, lbl in EXAMPLE_BANK:
            lines.append(f"Input: {t}\nOutput: {lbl}")
        lines.append(f"Input: {complaint}\nOutput:")
        prompt = "\n".join(lines)

        # Match closest example in bank by word overlap
        q_set = set(complaint.lower().split())
        best_ex = max(EXAMPLE_BANK, key=lambda ex: len(q_set & set(ex[0].lower().split())))
        return best_ex[1], best_ex, prompt

    def write_log(self, mode: str, query: str, output: str):
        ts = datetime.datetime.now().isoformat(timespec="seconds")
        with open(LOG_FILE, "a", encoding="utf-8") as f:
            f.write(f"[{ts}] MODE={mode} | QUERY={query} | OUTPUT={output}\n")

    def run(self, scripted_inputs: list = None):
        print("=" * 72)
        print(f"SWIFTBITE HELP DESK CHATBOT (Policy: {len(LONG_POLICY_TEXT.split())} words, {len(self.chunks)} chunks)")
        print("=" * 72)
        it = iter(scripted_inputs) if scripted_inputs is not None else None

        def ask(p: str) -> str:
            if it is not None:
                v = next(it)
                print(f"{p}{v}")
                return v
            return input(p)

        while True:
            print("\nMenu: [1] Ask Policy Question (RAG)  [2] Classify Complaint (Few-Shot)  [3] Exit")
            choice = ask("Select option (1-3): ").strip()

            if choice == "1":
                q = ask("  Enter policy question: ").strip()
                if not q:
                    print("  [Error] Question cannot be empty. Please try again.")
                    continue
                ctx = self.retrieve_top3(q)
                prompt = self.build_rag_prompt(q, ctx)
                self.policy_count += 1
                print(f"\n  --- Top-3 Retrieved Context Chunks ({len(ctx)}) ---")
                for i, c in enumerate(ctx, start=1):
                    print(f"  [{i}] {c[:115]}...")
                print("\n  --- Structured RAG Prompt ---")
                print("  " + prompt.replace("\n", "\n  "))
                self.write_log("RAG", q, f"Retrieved {len(ctx)} chunks")

            elif choice == "2":
                comp = ask("  Describe your complaint: ").strip()
                if not comp:
                    print("  [Error] Complaint text cannot be blank. Please try again.")
                    continue
                pred_lbl, closest, prompt = self.classify_complaint(comp)
                self.complaint_count += 1
                print(f"\n  --- Few-Shot Prompt Built ({len(EXAMPLE_BANK)} examples) ---")
                print(f"  Predicted Category : {pred_lbl}")
                print(f"  Closest Example    : '{closest[0]}' -> {closest[1]}")
                self.write_log("Classify", comp, pred_lbl)

            elif choice == "3":
                print("\n" + "=" * 72)
                print("SESSION SUMMARY")
                print("=" * 72)
                print(f"Total policy questions asked (RAG)     : {self.policy_count}")
                print(f"Total complaints classified (Few-Shot) : {self.complaint_count}")
                print(f"Session log saved to                   : {LOG_FILE}")
                break
            else:
                print("  [Error] Invalid choice. Please enter 1, 2, or 3.")


if __name__ == "__main__":
    import os
    if os.path.exists(LOG_FILE):
        os.remove(LOG_FILE)
    bot = HelpDeskCapstone()
    demo = [
        "1", "",  # Empty validation test
        "1", "How long does a digital refund take to settle?",
        "2", "",  # Blank complaint validation test
        "2", "My pizza arrived cold and soggy today",
        "3"
    ]
    bot.run(scripted_inputs=demo)
