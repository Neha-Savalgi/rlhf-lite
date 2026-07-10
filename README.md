<div align="center">

# RLHF-Lite

**A from-scratch RLHF pipeline — SFT → Reward Model → PPO — across four domains, in one notebook.**

*No TRL. No high-level RLHF library. Raw `transformers`, `peft`, and a hand-rolled PPO loop.*

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![HuggingFace](https://img.shields.io/badge/🤗%20Transformers-yellow)](https://huggingface.co/docs/transformers)
[![PEFT](https://img.shields.io/badge/PEFT-LoRA-9146FF)](https://huggingface.co/docs/peft)
[![Gradio](https://img.shields.io/badge/Gradio-Demo-F97316?logo=gradio&logoColor=white)](https://gradio.app/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](#license)

</div>

---

## What This Is

RLHF-Lite implements the full RLHF pipeline **by hand** — Supervised Fine-Tuning, a Bradley-Terry Reward Model, and a custom REINFORCE + KL-penalty PPO loop — and runs it across **four independent domains** with one shared training recipe and one model family. It ships as a single end-to-end notebook: run it top to bottom and you get trained checkpoints, evaluation metrics, and a live Gradio demo comparing **Base → SFT → PPO** outputs side by side.

> **Research question:** Does the benefit of PPO over SFT depend on task type — objective vs. subjective?
>
> **Answer:** Yes. PPO adds real gains on subjective tasks (customer support, creative writing) and essentially nothing on objective tasks (code), where SFT alone already captures the ceiling.

## Tech Stack

| Layer | Tools |
|---|---|
| **Models** | Qwen2.5-7B-Instruct · Qwen2.5-Coder-7B-Instruct |
| **Fine-tuning** | 🤗 `transformers` · `peft` (LoRA) · `datasets` |
| **RL** | Custom PPO / REINFORCE + KL-penalty loop (pure PyTorch, no TRL) |
| **Reward Modeling** | `AutoModelForSequenceClassification` + LoRA, Bradley-Terry pairwise loss |
| **Evaluation** | ROUGE-L · BLEU · BERTScore · Perplexity · pass@1 (execution-based) · LLM-as-judge (Anthropic API) |
| **Demo** | Gradio `Blocks` (multi-tab, lazy model loading) |
| **Compute** | A100 GPU (Google Colab) |
| **Storage** | Google Drive (checkpointing between stages) |

## The Pipeline

Every domain runs through the same three stages:

```
   ┌─────────┐        ┌──────────────┐        ┌─────────┐
   │   SFT   │ ─────▶ │ Reward Model │ ─────▶ │   PPO   │
   └─────────┘        └──────────────┘        └─────────┘
   LoRA fine-tune      Bradley-Terry           REINFORCE
   on domain data       pairwise loss          + KL penalty
```

**1 · SFT** — LoRA (r=16, α=32) on attention (q,k,v,o) + MLP (gate,up,down) projections. 11,400 examples/domain, 3 epochs, cosine LR, bf16. Completion-only masking (`label = -100` on instruction tokens) is baked in at preprocessing time.

**2 · Reward Model** — Scalar head + rank-8 LoRA, trained with `-log(sigmoid(score_chosen − score_rejected))`. Preference pairs are constructed differently per domain — execution-verified for code, rubric-scored for support, ROUGE-referenced for email, judge-labeled for creative writing.

**3 · PPO** — Custom loop optimizing `reward − kl_coef × KL(policy ‖ reference)`, where the reference is a frozen copy of the merged SFT model acting as an anchor against reward hacking. 2 epochs, `kl_coef = 0.1`.

LoRA weights are merged (`merge_and_unload()`) and checkpointed to Drive after every stage, so the notebook can resume from any point without retraining earlier stages.

## Results

| Domain | Key Metric | Base | SFT | PPO |
|---|---|---:|---:|---:|
| **Code** | pass@1 | 0.00 | 0.75 | 0.75 |
| **Customer Support** | Helpfulness | 0.527 | 0.788 | **0.822** |
| **Email** | Subject BLEU | 2.30 | **22.05** | 20.85 |
| **Creative Writing** | BERTScore | 0.808 | 0.815 | **0.816** |

**Takeaway:** SFT drives most of the quality gain everywhere. PPO's marginal contribution shows up only on subjective, preference-driven tasks (Support: +3.4% over SFT) — on objective tasks like Code, PPO has no signal left to push once SFT has already solved correctness.

<details>
<summary><strong>Full per-domain metrics, preference pair construction, and RM/PPO training curves</strong></summary>

**Code** (Qwen2.5-Coder-7B-Instruct) — Alpaca (coding) + CodeAlpaca-20K, 11,400 examples. Pairs: 4 HumanEval solutions/problem at temps [0.2, 0.6, 1.0, 1.4], executed via subprocess → 106 verified pairs. RM loss 0.44→0.22 (chosen 8.44 / rejected 1.80). PPO reward 8.09→7.92.

**Customer Support** (Qwen2.5-7B-Instruct) — Bitext customer-support, 27 intents, 11,400 examples. Pairs: 4 replies/prompt scored on a helpfulness rubric → 43 pairs. RM loss 0.74→0.36 (chosen 6.63 / rejected 4.84). PPO reward 5.85→5.68. ROUGE-L 0.186→0.437→0.445.

**Email** (Qwen2.5-7B-Instruct) — AESLC, 11,400 examples. Pairs: 4 subject lines/email scored by ROUGE-L vs. gold + brevity → 37 pairs. RM loss 0.62→0.37 (chosen 9.31 / rejected 5.69). PPO reward 8.05→7.87. ROUGE-L 0.260→0.389→0.387.

**Creative Writing** (Qwen2.5-7B-Instruct) — `euclaise/writingprompts`, 11,400 examples. Pairs: 2 stories/prompt at different temps, LLM-judged (Anthropic API + deterministic fallback) → 37 pairs. RM loss 1.27→0.27 (chosen 5.97 / rejected 2.14). PPO reward 0.70→0.78. Perplexity 23.30→17.16→17.14. Quality judge score 7.59→2.83→2.67 — a **metric artifact**: the judge was calibrated to the base model's florid style and penalized the more concise, prompt-aligned SFT/PPO outputs.

</details>

## Interactive Demo

The notebook ends with a **Gradio `Blocks`** app — one tab per domain, each showing **Base / SFT / PPO** completions for the same prompt side by side, plus a live scoring table (ROUGE-L, BERTScore, and the domain-specific metric).

- Models load **lazily per tab** to stay within VRAM — switching domains frees the previous domain's weights
- `share=True` gives a public demo link straight from Colab
- Comes preloaded with example prompts per domain

```python
# Launch from the final notebook cell
demo.launch(share=True)
```

## Run It

Everything — training, evaluation, and the demo — runs from a single notebook, end to end, on a Colab A100.

1. Open the notebook in Colab and set the runtime to **A100**
2. Run all cells top to bottom — each stage (SFT → RM → PPO) checkpoints to Google Drive automatically
3. The final cells launch the Gradio demo inline

> **Note:** full end-to-end training across all four domains is compute-heavy. Pre-trained checkpoints can be loaded directly to skip straight to the PPO stage or the demo — see the notebook's checkpoint-loading cell.

## Key Findings

- **PPO's value is task-dependent.** Real gains on subjective tasks (Support +3.4% over SFT); zero movement on objective tasks (Code pass@1) once SFT has already solved correctness.
- **Secondary metrics mislead on code.** Perplexity rose and ROUGE-L fell post-SFT even as pass@1 jumped 0%→75%, because SFT taught clean, minimal code against a test set with mixed prose+code. pass@1 is the only trustworthy signal for code quality here.
- **LLM-judge scores can penalize genuine improvement.** Creative writing "quality" dropped post-SFT despite BERTScore and perplexity both improving, because the judge was anchored to the base model's verbose style rather than task-appropriate concision.

## Bugs Fixed Along the Way

| Issue | Fix |
|---|---|
| `human-eval` install fails on Colab | Dropped the pip install; load HumanEval from `openai/openai_humaneval` on HF + custom subprocess execution harness |
| `torchao` version mismatch in PEFT | Pinned `torchao>=0.16.0` in the install cell |
| `ImportError: VideoReader` from `torchvision.io` | Removed `.set_format("torch")` calls — `DefaultDataCollator` handles tensor conversion without triggering the torchvision import |

## Limitations

- Preference pair sets are small (37–106/domain), reflecting the cost of execution-verification and LLM-judge labeling at this scale
- The creative writing quality judge is not calibrated for the stylistic shift SFT induces (see Key Findings)
- PPO used a fixed `kl_coef` and 2 epochs — no hyperparameter sweep was performed




