"""
LeakBench - Step 1: Load MMLU benchmark questions.

This script downloads the MMLU benchmark from HuggingFace
and prints the first 10 questions to verify everything works.
"""

from datasets import load_dataset


def load_mmlu_sample(num_questions: int = 10):
    """Load the first N questions from MMLU and print them nicely."""
    
    print("Downloading MMLU from HuggingFace...")
    print("(First run will take 1-2 minutes. Later runs are instant.)\n")
    
    # Load the MMLU dataset - "all" means all 57 subjects mixed together
    # We only load the "test" split (the part models are evaluated on)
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
        
        # answer is an integer 0-3, convert to letter
        correct_letter = ["A", "B", "C", "D"][row["answer"]]
        print(f"   Correct: {correct_letter}")
        print("-" * 70)


if __name__ == "__main__":
    load_mmlu_sample(num_questions=10)