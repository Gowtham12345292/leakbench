"""
LeakBench - Benchmark standardization.

Converts different benchmark formats (MMLU, GSM8K) into a unified schema
so downstream contamination tests can work on any benchmark uniformly.

Unified schema:
    {
        "benchmark":      "mmlu" | "gsm8k",
        "question_id":    unique identifier, e.g. "mmlu_0042",
        "prompt":         full text ready to feed to an LLM,
        "correct_answer": the gold answer as a string ("B" or "72"),
        "metadata":       benchmark-specific extras (subject, reasoning chain, etc.)
    }
"""

from datasets import load_dataset

from load_benchmarks import extract_final_answer


# ---------------------------------------------------------------------------
# MMLU -> unified format
# ---------------------------------------------------------------------------
def standardize_mmlu(limit: int | None = None, seed: int = 42) -> list[dict]:
    """
    Load MMLU and convert every row into the unified schema.
    
    Shuffles the dataset with a fixed seed so sampling is random across
    subjects but reproducible across runs.
    """
    
    dataset = load_dataset("cais/mmlu", "all", split="test")
    
    # Shuffle first so subject ordering doesn't bias our sample
    dataset = dataset.shuffle(seed=seed)
    
    if limit is not None:
        dataset = dataset.select(range(limit))
    
    standardized = []
    for i, row in enumerate(dataset):
        prompt = (
            f"Question: {row['question']}\n"
            f"A) {row['choices'][0]}\n"
            f"B) {row['choices'][1]}\n"
            f"C) {row['choices'][2]}\n"
            f"D) {row['choices'][3]}\n"
            f"Answer:"
        )
        correct_letter = ["A", "B", "C", "D"][row["answer"]]
        
        standardized.append({
            "benchmark": "mmlu",
            "question_id": f"mmlu_{i:05d}",
            "prompt": prompt,
            "correct_answer": correct_letter,
            "metadata": {
                "subject": row["subject"],
                "choices": row["choices"],
            },
        })
    
    return standardized


# ---------------------------------------------------------------------------
# GSM8K -> unified format
# ---------------------------------------------------------------------------

def standardize_gsm8k(limit: int | None = None, seed: int = 42) -> list[dict]:
    """Load GSM8K and convert every row into the unified schema."""
    
    dataset = load_dataset("openai/gsm8k", "main", split="test")
    dataset = dataset.shuffle(seed=seed)
    
    if limit is not None:
        dataset = dataset.select(range(limit))
    
    standardized = []
    for i, row in enumerate(dataset):
        prompt = f"Question: {row['question']}\nAnswer:"
        final_answer = extract_final_answer(row["answer"])
        
        standardized.append({
            "benchmark": "gsm8k",
            "question_id": f"gsm8k_{i:05d}",
            "prompt": prompt,
            "correct_answer": final_answer,
            "metadata": {
                "full_reasoning": row["answer"],
            },
        })
    
    return standardized


# ---------------------------------------------------------------------------
# Save & load (avoid re-downloading/re-processing every run)
# ---------------------------------------------------------------------------

import json
from pathlib import Path

DATA_DIR = Path(__file__).parent.parent / "data"


def save_standardized(items: list[dict], filename: str) -> Path:
    """Save a list of standardized items to a JSON file in /data."""
    DATA_DIR.mkdir(exist_ok=True)
    path = DATA_DIR / filename
    with open(path, "w", encoding="utf-8") as f:
        json.dump(items, f, indent=2, ensure_ascii=False)
    print(f"Saved {len(items)} items to {path}")
    return path


def load_standardized(filename: str) -> list[dict]:
    """Load a previously-saved standardized benchmark from /data."""
    path = DATA_DIR / filename
    with open(path, "r", encoding="utf-8") as f:
        items = json.load(f)
    print(f"Loaded {len(items)} items from {path}")
    return items


# ---------------------------------------------------------------------------
# Demo
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    # Build and save both benchmarks
    print("Building MMLU standardized set (first 100 questions)...")
    mmlu = standardize_mmlu(limit=100)
    save_standardized(mmlu, "mmlu_standardized.json")
    
    print("\nBuilding GSM8K standardized set (first 100 questions)...")
    gsm8k = standardize_gsm8k(limit=100)
    save_standardized(gsm8k, "gsm8k_standardized.json")
    
    # Test loading back from disk
    print("\n--- Verifying load-from-disk works ---")
    mmlu_loaded = load_standardized("mmlu_standardized.json")
    gsm8k_loaded = load_standardized("gsm8k_standardized.json")
    
    print(f"\nSample MMLU item:\n{json.dumps(mmlu_loaded[0], indent=2)}")