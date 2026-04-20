"""
Quick script to inspect the raw responses from the model.
Helps debug why our parser is failing.
"""

import json
from pathlib import Path

DATA_DIR = Path(__file__).parent.parent / "data"
results_file = DATA_DIR / "results_llama-3.1-8b-instant_mmlu.json"

with open(results_file, "r", encoding="utf-8") as f:
    data = json.load(f)

print(f"Model: {data['model']}")
print(f"Accuracy: {data['accuracy']:.1%}")
print(f"Total questions: {data['num_questions']}")
print("=" * 70)

# Show the first 5 raw responses in detail
for i, r in enumerate(data["results"][:5]):
    print(f"\n--- Question {i+1} ---")
    print(f"Correct answer: {r['correct_answer']}")
    print(f"Parser extracted: {r['predicted']}")
    print(f"Raw response from model:")
    print(f">>> {r['raw_response']}")
    print(f"<<< (length: {len(r['raw_response'])} chars)")