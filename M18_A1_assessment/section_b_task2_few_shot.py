# Section B - Task 2: Few-Shot Complaint Classifier Prompt Builder

EXAMPLES = [
    ("My order was supposed to arrive at 7:00 PM but reached at 7:55 PM.", "Late Delivery"),
    ("I ordered Paneer Butter Masala but received Dal Makhani instead.", "Wrong Item"),
    ("The garlic naan and masala chaas were missing from the sealed bag.", "Missing Item"),
    ("The pizza arrived cold, soggy, and tasted stale.", "Poor Quality"),
]


def add_example(text: str, label: str) -> None:
    """Append a new labelled (text, label) pair to the EXAMPLES list."""
    EXAMPLES.append((text.strip(), label.strip()))


def build_few_shot_prompt(complaint_text: str) -> str:
    """Insert all labelled examples and append the new complaint with a blank Output line."""
    lines = [
        "Classify the following food delivery customer complaint into exactly one category:",
        "['Late Delivery', 'Wrong Item', 'Missing Item', 'Poor Quality'].",
        "",
    ]
    for ex_text, ex_label in EXAMPLES:
        lines.append(f"Input: {ex_text}")
        lines.append(f"Output: {ex_label}")
        lines.append("")
    lines.append(f"Input: {complaint_text.strip()}")
    lines.append("Output:")
    return "\n".join(lines)


if __name__ == "__main__":
    print("=" * 72)
    print("SECTION B - TASK 2: FEW-SHOT COMPLAINT CLASSIFIER PROMPT BUILDER")
    print("=" * 72)

    q1 = "The delivery partner took 50 minutes longer than the ETA shown on the app."
    print("\n--- Prompt 1 (Before add_example: 4 examples) ---")
    print(build_few_shot_prompt(q1))

    # Add a new example and confirm it appears in subsequent prompts
    add_example("My noodles were completely spilled and smelled burnt.", "Poor Quality")

    q2 = "You forgot to pack the gulab jamun dessert I paid for."
    print("\n--- Prompt 2 (After add_example: 5 examples) ---")
    print(build_few_shot_prompt(q2))
