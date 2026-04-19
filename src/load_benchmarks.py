"""
LeakBench - Benchmark loaders.

Loads popular LLM benchmarks (MMLU, GSM8K) from HuggingFace
into a consistent format for contamination analysis.
"""

import re
from datasets import load_dataset


# ---------------------------------------------------------------------------
# MMLU - Multiple-choice knowledge benchmark (57 subjects, 14k questions)
# ---------------------------------------------------------------------------

def load_mmlu_sample(num_questions: int = 10):
    """Load the first N questions from MMLU and print them nicely."""
    
    print("Downloading MMLU from HuggingFace...")
    dataset = load_dataset("cais/mmlu", "all", split="test")
    
    print(f"Loaded {len(dataset)} total MMLU questions.")
    print(f"Showing the first {num_questions}:\n")
    print("=" * 70)
    
    for i in range(num_questions):
        row = dataset[i]
        print(f"\nQuestion {i + 1}  |  Subject: {row['subject']}")
        print(f"Q: {row['question']}")
        print(f"   A) {row['choices'][0]}")
        print(f"   B) {row['choices'][1]}")
        print(f"   C) {row['choices'][2]}")
        print(f"   D) {row['choices'][3]}")
        correct_letter = ["A", "B", "C", "D"][row["answer"]]
        print(f"   Correct: {correct_letter}")
        print("-" * 70)


# ---------------------------------------------------------------------------
# GSM8K - Grade School Math reasoning benchmark (8.5k word problems)
# ---------------------------------------------------------------------------

def extract_final_answer(answer_text: str) -> str:
    """
    GSM8K answers end with '#### <number>' marking the final answer.
    Example: '... Natalia sold 72 clips altogether.\n#### 72'
    This function extracts just the '72'.
    """
    match = re.search(r"####\s*(.+)", answer_text)
    return match.group(1).strip() if match else "UNKNOWN"


def load_gsm8k_sample(num_questions: int = 5):
    """Load the first N questions from GSM8K and print them nicely."""
    
    print("Downloading GSM8K from HuggingFace...")
    dataset = load_dataset("openai/gsm8k", "main", split="test")
    
    print(f"Loaded {len(dataset)} total GSM8K questions.")
    print(f"Showing the first {num_questions}:\n")
    print("=" * 70)
    
    for i in range(num_questions):
        row = dataset[i]
        final_answer = extract_final_answer(row["answer"])
        
        print(f"\nQuestion {i + 1}")
        print(f"Q: {row['question']}")
        print(f"\nReasoning:\n{row['answer']}")
        print(f"\n>>> Final answer: {final_answer}")
        print("-" * 70)


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("\n" + "=" * 70)
    print("LEAKBENCH - BENCHMARK LOADER")
    print("=" * 70 + "\n")
    
    # Run MMLU sample
    load_mmlu_sample(num_questions=3)  # reduced to 3 since we've seen it work
    
    print("\n\n")
    
    # Run GSM8K sample
    load_gsm8k_sample(num_questions=5)