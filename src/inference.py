"""
LeakBench - LLM inference engine.

Sends standardized benchmark questions to an LLM (via Groq API)
and records predictions for later contamination analysis.

Usage:
    python src/inference.py                → original MMLU
    python src/inference.py paraphrased    → paraphrased MMLU
"""

import os
import re
import sys
import json
import time
from pathlib import Path
from dotenv import load_dotenv
from groq import Groq


# ---------------------------------------------------------------------------
# Setup
# ---------------------------------------------------------------------------

load_dotenv()
client = Groq(api_key=os.getenv("GROQ_API_KEY"))
DATA_DIR = Path(__file__).parent.parent / "data"


# ---------------------------------------------------------------------------
# Core inference
# ---------------------------------------------------------------------------

def ask_model(prompt: str, model: str = "llama-3.1-8b-instant") -> str:
    """Send prompt to a Groq-hosted model. Force single-letter answer."""
    system_message = (
        "You are answering multiple-choice questions. "
        "Respond with ONLY the letter of the correct answer (A, B, C, or D). "
        "Do not explain. Do not add any other text. "
        "Your entire response must be a single letter."
    )
    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system_message},
            {"role": "user", "content": prompt},
        ],
        temperature=0,
        max_tokens=5,
    )
    return response.choices[0].message.content.strip()


# ---------------------------------------------------------------------------
# Answer extraction
# ---------------------------------------------------------------------------

def extract_mmlu_answer(raw_response: str) -> str:
    """Extract the single letter A/B/C/D from any response format."""
    match = re.search(r"\b([A-D])\b", raw_response)
    return match.group(1) if match else "UNKNOWN"


# ---------------------------------------------------------------------------
# Benchmark runner
# ---------------------------------------------------------------------------

def run_mmlu_benchmark(
    model: str = "llama-3.1-8b-instant",
    num_questions: int = 30,
    input_file: str = "mmlu_standardized.json",
):
    """Run a model on N MMLU questions, print live progress, save results."""
    with open(DATA_DIR / input_file, "r", encoding="utf-8") as f:
        questions = json.load(f)

    questions = questions[:num_questions]

    print(f"Running {model} on {len(questions)} questions from {input_file}\n")
    print("=" * 70)

    results = []
    correct_count = 0

    for i, q in enumerate(questions):
        raw = ask_model(q["prompt"], model=model)
        predicted = extract_mmlu_answer(raw)
        is_correct = predicted == q["correct_answer"]
        if is_correct:
            correct_count += 1

        mark = "[OK]" if is_correct else "[X] "
        print(f"[{i+1:3d}/{len(questions)}] {mark}  "
              f"predicted={predicted}  correct={q['correct_answer']}  "
              f"subject={q['metadata']['subject']}")

        results.append({
            "question_id": q["question_id"],
            "subject": q["metadata"]["subject"],
            "raw_response": raw,
            "predicted": predicted,
            "correct_answer": q["correct_answer"],
            "is_correct": is_correct,
        })

        time.sleep(0.2)

    accuracy = correct_count / len(questions)
    print("=" * 70)
    print(f"\nFinal accuracy: {correct_count}/{len(questions)} = {accuracy:.1%}")

    # Tag output with input file stem so original vs paraphrased don't collide
    input_tag = Path(input_file).stem
    output_file = DATA_DIR / f"results_{model.replace('/', '_')}_{input_tag}.json"
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump({
            "model": model,
            "benchmark": input_tag,
            "num_questions": len(questions),
            "accuracy": accuracy,
            "results": results,
        }, f, indent=2, ensure_ascii=False)

    print(f"\nSaved full results to: {output_file}")
    return results


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    # Usage:
    #   python src/inference.py                                      (8B original, 100 Qs)
    #   python src/inference.py paraphrased                          (8B paraphrased, 100 Qs)
    #   python src/inference.py original llama-3.3-70b-versatile     (70B original, 100 Qs)
    #   python src/inference.py paraphrased llama-3.3-70b-versatile  (70B paraphrased, 100 Qs)

    mode = sys.argv[1] if len(sys.argv) > 1 else "original"
    model_name = sys.argv[2] if len(sys.argv) > 2 else "llama-3.1-8b-instant"

    input_file = "mmlu_paraphrased.json" if mode == "paraphrased" else "mmlu_standardized.json"

    run_mmlu_benchmark(
        model=model_name,
        num_questions=100,
        input_file=input_file,
    )