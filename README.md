# Revisiting GSM-Symbolic / GSM-NoOp on 2026 frontier models

Code for the experiments in [Revisiting GSM-Symbolic: Do 2026 Frontier Models Still Fail at Confounded Grade School Math?](https://www.benjaminsturgeon.com/inkhaven-day-8/).

**Short version:** the GSM-Symbolic paper (Mirzadeh et al., Apple, ICLR 2025) reported that adding an irrelevant "NoOp" clause to a grade-school math question collapses LLM accuracy (~25–65 pp). We regenerate a NoOp set, but **audit the distractors for genuine irrelevance with an independent model (GPT-5.5)**. On the audited set the drop essentially vanishes for Opus 4.6, Haiku 4.5, and GPT-4o (none statistically distinguishable from zero). The original effect appears to be models reasonably hedging on *ambiguous* clauses, not a pattern-matching failure.

## Pipeline

1. **Generate** distractors over a 100-template × 10-instance GSM-Symbolic subset — `generate_noop_100.py` (Claude Opus 4.6).
2. **Audit** each distractor TRULY_IRRELEVANT / AMBIGUOUS / ACTUALLY_RELEVANT — `audit100_gpt55.py` (GPT-5.5, independent of the generator); `audit_noop_100.py` is the Opus cross-check.
3. **Evaluate** baseline / unaudited / audited for each model — `run_one.py <model_id> <dataset> <limit>`.
4. **Analyse** — `analyze_100.py`, `analyze_gpt55.py` (per-template accuracy, template-clustered bootstrap CIs).

8-shot CoT, temperature 0 (reasoning models forced to 1), last-number extraction — matching the original protocol. `gpt-4o` pins to `gpt-4o-2024-08-06`, the snapshot current when the paper was published.

## Setup

```bash
pip install anthropic openai requests
cp .env.example .env   # add your keys
```

`.env` keys: `ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, `OPENROUTER_API_KEY`. Loaded by `load_env.py`.

## Data

Generated distractors, audits, and per-model results: **[Experimental-Orange/gsm-noop-audited on Hugging Face](https://huggingface.co/datasets/Experimental-Orange/gsm-noop-audited)**.

## Attribution & license

The GSM-Symbolic templates under `data/` and the generated NoOp clauses derived from them are © 2024 Apple Inc., redistributed under Apple's sample-code license (see `data/LICENSE`); Apple's name may not be used to endorse derivatives. Original paper: <https://machinelearning.apple.com/research/gsm-symbolic>. Our code in this repo is MIT-licensed (see `LICENSE`).
