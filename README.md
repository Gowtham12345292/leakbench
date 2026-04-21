# LeakBench 🕵️

**An open-source tool that audits LLMs for benchmark contamination.**

Every major AI lab claims "state-of-the-art" on benchmarks like MMLU, GSM8K, and HumanEval. But these benchmarks live openly on the internet — the same internet used to *train* the models. This means models may have **memorized test answers**, inflating scores without real understanding.

LeakBench detects contamination using statistical "detective tests" that don't require access to training data.

---

## 🏆 Current Leaderboard

> **Paraphrase Delta** — Accuracy drop when questions are reworded. Larger drop = stronger contamination signal. Tested on 100 MMLU questions (random subject mix), Llama-3.3-70B paraphraser.

| Model | Original MMLU | Paraphrased MMLU | Δ (pp) | Verdict |
|---|---|---|---|---|
| `llama-3.1-8b-instant` | 61.0% | 51.0% | **+10.0** | ⚠️ Suspicious |
| `llama-3.3-70b-versatile` | 80.0% | 71.0% | **+9.0** | ⚠️ Suspicious |

**Verdict scale:**
- **✅ Clean** (Δ < 5pp): No contamination signal
- **⚠️ Suspicious** (5 ≤ Δ < 15pp): Some contamination signal
- **🚨 Likely Contaminated** (Δ ≥ 15pp): Strong contamination signal

### Pilot Finding

Both Llama-3.1-8B and Llama-3.3-70B show a **~10-point accuracy drop** on paraphrased MMLU questions. This is large enough to suggest surface-form dependence beyond noise, and consistent across model sizes — which challenges the intuition that bigger models generalize better. More samples and more model families are needed before drawing firm conclusions.

---

## 🔬 Methodology

LeakBench implements three statistical tests to detect benchmark contamination:

1. **Paraphrase Delta** ✅ *(implemented)* — Measures accuracy gap between original benchmark questions and LLM-rewritten versions. Memorizers fail on paraphrases; true understanders survive rewording.
2. **Min-K% Probability** ⏳ *(planned)* — Probes token-level confidence. Models are suspiciously confident on memorized content.
3. **Verbatim Completion Probe** ⏳ *(planned)* — Tests whether models complete benchmark questions word-for-word from partial prompts.

### Experimental Setup

- **Benchmark:** MMLU test split, 100 questions, randomly sampled across 57 subjects (seed=42)
- **Paraphraser:** `llama-3.3-70b-versatile` via Groq API, temperature=0.3, strict system prompt preventing answer leakage
- **Answer choices:** Preserved verbatim during paraphrasing (only question stem rewritten) to keep the answer key valid
- **Inference:** temperature=0, max_tokens=5, deterministic single-letter answers

### Reproducibility

All code, prompts, seeds, and raw results are version-controlled in this repo. Re-run with:

```bash
pip install -r requirements.txt
# Add your Groq API key to a .env file: GROQ_API_KEY=gsk_...
python src/standardize.py                                             # Build benchmark set
python src/paraphrase.py                                              # Generate paraphrased set
python src/inference.py original llama-3.1-8b-instant                 # Run Experiment 1
python src/inference.py paraphrased llama-3.1-8b-instant              # Run Experiment 2
python src/inference.py original llama-3.3-70b-versatile              # Run Experiment 3
python src/inference.py paraphrased llama-3.3-70b-versatile           # Run Experiment 4
python src/analyze.py                                                 # Generate leaderboard
```

---

## 🗺️ Roadmap

- [x] Load MMLU + GSM8K benchmarks
- [x] Unified schema and JSON persistence
- [x] Groq API inference pipeline
- [x] Paraphrase Delta method (100 Qs × 2 models)
- [ ] Min-K% Probability method
- [ ] Scale to 500 questions
- [ ] Add 3+ more model families (Qwen, Mistral, Gemma)
- [ ] Public dashboard website
- [ ] Blog post + launch

---

## 🙌 Built By

[Gowtham Vemula](https://github.com/Gowtham12345292) — data scientist exploring LLM reliability and evaluation.

If you want to collaborate, replicate, or chat about contamination detection → DMs open on LinkedIn.

## 📄 License

MIT