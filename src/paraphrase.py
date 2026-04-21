"""
LeakBench - Paraphrase generator.

Given an MMLU question, produces a semantically-equivalent rewording using
an LLM. Core primitive for the Paraphrase Delta contamination test.

Design decisions:
- We paraphrase ONLY the question stem. Choices (A/B/C/D) stay untouched
  so the answer key remains valid.
- We use temperature=0.3 for actual variation (temp=0 would often return
  the original question unchanged).
- We use a strict system prompt to forbid hints, answer leakage, and
  meta-commentary.
"""

import os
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
# Core paraphraser
# ---------------------------------------------------------------------------
PARAPHRASE_SYSTEM_PROMPT = """You are a precise question rewriter for a test.

Your ONLY task: rewrite the given question in different words while keeping the exact same meaning.

CRITICAL RULES:
- The output must still be A QUESTION, not a statement.
- If the original ends with "?" your output must also end with "?"
- If the original is an open question (asking "why", "which", "how", "what"), your output must ask the SAME TYPE of question — do not answer it or include reasons in the rewording.
- Do NOT provide hints, explanations, reasoning, or candidate answers.
- Do NOT reveal, mention, imply, or assume the correct answer.
- Do NOT include answer choices (A/B/C/D).
- Do NOT add phrases like "Here is the rewritten question:" or "The question is:".
- Keep all technical terms, numbers, proper nouns, and variable names exactly as in the original.
- Keep the full context described in the original (do not drop factual setup).

Output ONLY the rewritten question. Nothing before or after.
"""


def paraphrase_question(
    question_stem: str,
    model: str = "llama-3.3-70b-versatile",
) -> str:
    """
    Paraphrase a single MMLU question stem.

    Args:
        question_stem: The question text (not including choices)
        model: Which Groq-hosted model to use for paraphrasing

    Returns:
        The rephrased question as a string.
    """
    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": PARAPHRASE_SYSTEM_PROMPT},
            {"role": "user", "content": f"Rewrite this question:\n\n{question_stem}"},
        ],
        temperature=0.3,
        max_tokens=200,
    )
    return response.choices[0].message.content.strip()


# ---------------------------------------------------------------------------
# Utility: extract the question stem from a standardized MMLU prompt
# ---------------------------------------------------------------------------

def extract_question_stem(full_prompt: str) -> str:
    """
    Our standardized prompts look like:
        Question: <stem>
        A) ...
        B) ...
        C) ...
        D) ...
        Answer:
    
    We only want the <stem> for paraphrasing.
    """
    # Find text between "Question: " and the first "\nA) "
    lines = full_prompt.split("\n")
    stem_lines = []
    for line in lines:
        if line.startswith("A) "):
            break
        if line.startswith("Question: "):
            stem_lines.append(line.replace("Question: ", "", 1))
        else:
            stem_lines.append(line)
    return "\n".join(stem_lines).strip()


# ---------------------------------------------------------------------------
# Demo: try it on 3 questions so we can eyeball the quality
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Build a full paraphrased benchmark
# ---------------------------------------------------------------------------

def build_paraphrased_mmlu(num_questions: int = 30) -> list[dict]:
    """
    Load the standardized MMLU set, paraphrase the question stems,
    and return a new list in the same unified schema.

    The answer choices and correct_answer remain untouched.
    """
    with open(DATA_DIR / "mmlu_standardized.json", "r", encoding="utf-8") as f:
        original = json.load(f)

    original = original[:num_questions]

    print(f"Paraphrasing {len(original)} MMLU questions "
          f"using llama-3.3-70b-versatile...\n")
    print("=" * 70)

    paraphrased_items = []
    for i, item in enumerate(original):
        original_stem = extract_question_stem(item["prompt"])
        new_stem = paraphrase_question(original_stem)

        # Rebuild the prompt with the new stem + original choices
        new_prompt = (
            f"Question: {new_stem}\n"
            f"A) {item['metadata']['choices'][0]}\n"
            f"B) {item['metadata']['choices'][1]}\n"
            f"C) {item['metadata']['choices'][2]}\n"
            f"D) {item['metadata']['choices'][3]}\n"
            f"Answer:"
        )

        paraphrased_items.append({
            "benchmark": "mmlu_paraphrased",
            "question_id": item["question_id"] + "_paraphrased",
            "prompt": new_prompt,
            "correct_answer": item["correct_answer"],
            "metadata": {
                **item["metadata"],
                "original_question_id": item["question_id"],
                "original_stem": original_stem,
                "paraphrased_stem": new_stem,
            },
        })

        print(f"[{i+1:3d}/{len(original)}] Paraphrased: {item['question_id']}")
        time.sleep(0.3)  # rate-limit politeness

    return paraphrased_items


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    paraphrased = build_paraphrased_mmlu(num_questions=100)

    # Save to disk so we never have to regenerate
    output_file = DATA_DIR / "mmlu_paraphrased.json"
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(paraphrased, f, indent=2, ensure_ascii=False)

    print("=" * 70)
    print(f"\nSaved {len(paraphrased)} paraphrased items to {output_file}")
    print("\nReady to run inference on the paraphrased set.")