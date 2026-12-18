# Section B - Task 1: Structured Prompt Builder for Food Delivery Chatbot

ALLOWED_ISSUE_TYPES = {"late delivery", "missing item", "wrong item"}

SYSTEM_PROMPT = (
    "Role: You are a customer support agent for a food delivery platform.\n"
    "Tone: Maintain a professional, empathetic, and helpful tone at all times.\n"
    "Constraint: Your response MUST NOT exceed 80 words."
)


def validate_issue_type(issue_type: str) -> str:
    """Validate that issue_type is one of the three allowed values."""
    cleaned = str(issue_type).strip().lower()
    if cleaned not in ALLOWED_ISSUE_TYPES:
        allowed_str = ", ".join(f"'{x}'" for x in sorted(ALLOWED_ISSUE_TYPES))
        raise ValueError(
            f"Invalid issue_type '{issue_type}'. Allowed values are: {allowed_str}."
        )
    return cleaned


def build_support_prompt(customer_name: str, order_id: str, issue_type: str) -> dict:
    """Validate issue_type and return the system + user prompt pair."""
    valid_issue = validate_issue_type(issue_type)
    user_message = (
        f"Customer Name: {customer_name}\n"
        f"Order ID: {order_id}\n"
        f"Issue Type: {valid_issue}\n"
        f"Please draft a helpful support response resolving this '{valid_issue}' issue "
        f"for {customer_name} regarding order {order_id}."
    )
    return {"system_prompt": SYSTEM_PROMPT, "user_message": user_message}


if __name__ == "__main__":
    test_cases = [
        ("Aarav Patel", "FD-4521", "late delivery"),
        ("Meera Shah", "FD-7830", "missing item"),
        ("Rohan Desai", "FD-9901", "burnt packaging"),  # Invalid -> triggers ValueError
    ]

    print("=" * 72)
    print("SECTION B - TASK 1: STRUCTURED PROMPT BUILDER")
    print("=" * 72)
    for idx, (name, oid, issue) in enumerate(test_cases, start=1):
        print(f"\n--- Test Case {idx}: ({name}, {oid}, '{issue}') ---")
        try:
            pair = build_support_prompt(name, oid, issue)
            print("[SYSTEM PROMPT]")
            print(pair["system_prompt"])
            print("[USER MESSAGE]")
            print(pair["user_message"])
        except ValueError as exc:
            print(f"[ERROR - Friendly Notice] Could not build prompt: {exc}")
