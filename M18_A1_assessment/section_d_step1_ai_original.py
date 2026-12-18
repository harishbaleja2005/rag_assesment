# Section D - Step 1: Original AI-Generated Code (Contains 4 Common Issues)
def run_ai_rag():
    with open("refund_policy.txt", "r") as f:
        text = f.read()
    chunks = [text[i:i+60] for i in range(0, len(text), 60)]  # BUG 1: mid-word split
    while True:
        q = input("Ask: ")
        if q == "quit":  # BUG 3: whitespace not stripped
            break
        top2 = chunks[:2]  # BUG 2: assumes >= 2 chunks
        prompt = f"Context: {top2}\nQuestion: {q}"  # BUG 4: no grounding instruction
        print(prompt)
        print("Answer: Refunds are handled within 5-7 business days.")
