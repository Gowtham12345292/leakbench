# LeakBench 🕵️

**The forensic tool that catches LLMs cheating on their exams.**

Every major AI lab claims their new model is "state-of-the-art" on benchmarks like MMLU, GSM8K, and HumanEval. But these benchmarks live openly on the internet — the same internet that gets scraped to *train* those models. This means models may have **memorized the test answers** during training, inflating their scores without actually being smarter.

LeakBench is an open-source auditor that detects benchmark contamination in large language models using three statistical "detective tests":

1. **Min-K% Probability** — catches when a model is suspiciously confident on rare words (indicates memorization)
2. **Paraphrase Delta** — measures the accuracy gap between original and reworded questions (memorizers fail on paraphrases)
3. **Verbatim Completion Probe** — tests whether the model can complete benchmark questions word-for-word from partial prompts

## Status

🚧 **Actively in development.** Building in the open. Follow along.

## Roadmap

- [x] Load MMLU benchmark
- [ ] Load GSM8K and HumanEval
- [ ] Standardize benchmark format
- [ ] Implement Min-K% Prob contamination test
- [ ] Implement Paraphrase Delta test
- [ ] Implement Verbatim Completion Probe
- [ ] Run across 10+ frontier & open-source models
- [ ] Public leaderboard
- [ ] Blog post + launch

## Author

Built by [Gowtham Vemula](https://github.com/Gowtham12345292) — a data scientist exploring LLM reliability and evaluation.

## License

MIT