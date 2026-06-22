# RLHF-Lite: Preference Tuning for Code Generation

> **Research Question:** Can preference tuning (RLHF) make a small language model produce better coding responses than supervised fine-tuning alone?

![Status](https://img.shields.io/badge/Phase%202-In%20Progress-yellow)
![Course](https://img.shields.io/badge/COSC%20088-Summer%202026-blue)
![Model](https://img.shields.io/badge/Model-Qwen2.5--Coder--7B-8B2BE2)
![Hardware](https://img.shields.io/badge/GPU-RTX%20PRO%206000%20Blackwell%2096GB-76B900?logo=nvidia&logoColor=white)

## Overview

A full end-to-end RLHF pipeline — Supervised Fine-Tuning → Reward Model → PPO — applied to code generation. Built to test whether a learned reward signal from human preference data can push a small model beyond what SFT alone achieves, measured by **execution-based evaluation** (pass@1 on HumanEval and MBPP).

**Pipeline:**
```
CodeAlpaca-20K ──┐
                  ├──► Data Filtering (~12k examples) ──► SFT (QLoRA) ──► Reward Model ──► PPO ──► Eval
Alpaca (filtered)──┘
```

---

## Phase 1 — Complete ✅

### What We Built

Implemented the full RLHF pipeline end-to-end in a single Google Colab notebook:

**1. Supervised Fine-Tuning (SFT)**
- Base model: `Qwen/Qwen2-1.5B-Instruct`
- Dataset: Filtered Alpaca + CodeAlpaca-20K (~12,000 examples)
- Method: 4-bit QLoRA — completion-only labels (loss computed on response tokens only, not instructions)

**2. Reward Model**
- Trained on synthetic preference pairs: *chosen* = SFT response, *rejected* = truncated version
- Loss: Bradley-Terry pairwise ranking loss

**3. PPO**
- REINFORCE-style policy gradient loop
- KL penalty against frozen SFT reference model to prevent reward hacking

### Phase 1 Results

| Metric | Base | SFT | PPO |
|---|---|---|---|
| Perplexity ↓ | 3.70 | 4.29 | 4.29 |
| ROUGE-L ↑ | 0.219 | **0.641** | 0.636 |
| BERTScore F1 ↑ | 0.877 | **0.939** | 0.939 |

SFT showed strong improvement over base. PPO held steady — KL penalty working as intended. Qualitatively, SFT/PPO responses shifted from verbose explanations to **clean, direct code output**.

---

## What Changed — Advisor Feedback

Phase 1 revealed two key limitations:

1. **Evaluation mismatch**: ROUGE-L and BERTScore measure text similarity, not functional correctness. Two functions can look identical but one fails; or look completely different but both pass. Code evaluation requires execution.

2. **Weak reward signal**: Synthetic preference pairs (truncated = rejected) produce a signal too weak to meaningfully improve over SFT.

---

## Phase 2 — In Progress 🔨

### Stronger Model
Upgrading to **`Qwen2.5-Coder-7B-Instruct`** — purpose-built for coding, significantly higher baseline on coding benchmarks. NVIDIA RTX PRO 6000 Blackwell (96 GB VRAM) enables full bf16 precision for 7B with no quantization needed.

### Better Preference Data
- Real coding datasets: CodeAlpaca, OSS-Instruct style data
- Preference pairs constructed from actual correctness: *chosen* = passing solution, *rejected* = buggy/failing solution — a meaningfully stronger reward signal

### Execution-Based Evaluation

| Benchmark | Size | Type |
|---|---|---|
| **HumanEval** | 164 problems | Unit test pass@1 (primary) |
| **MBPP** | 374 problems | Unit test pass@1 (primary) |
| **EvalPlus** (HumanEval+) | 80× more test cases | Reduces false positives |
| LiveCodeBench / BigCodeBench | Subset | Contamination-free, aspirational |

ROUGE-L and BERTScore retained as supplementary metrics only.

### Target Claim
> PPO with a learned reward model improves pass@1 on coding benchmarks beyond what SFT alone achieves.

---

## Project Structure

```
rlhf-lite/
├── phase1/
│   ├── rlhf_pipeline_phase1.ipynb   # Full SFT + Reward Model + PPO (Qwen2-1.5B, QLoRA)
│   └── results/
│       └── phase1_metrics.md        # Perplexity, ROUGE-L, BERTScore results
├── phase2/
│   ├── sft_qwen_coder_7b.ipynb      # SFT on Qwen2.5-Coder-7B (in progress)
│   ├── reward_model.ipynb           # Reward model with real preference pairs
│   ├── ppo_training.ipynb           # PPO training loop
│   └── evaluation/
│       ├── humaneval_eval.ipynb     # pass@1 on HumanEval
│       └── mbpp_eval.ipynb          # pass@1 on MBPP
└── requirements.txt
```

---

## Tech Stack

- **Models**: Qwen2-1.5B-Instruct (Phase 1), Qwen2.5-Coder-7B-Instruct (Phase 2)
- **Fine-tuning**: QLoRA via PEFT (Phase 1), full bf16 (Phase 2)
- **Training**: HuggingFace TRL — SFTTrainer, PPOTrainer
- **Evaluation**: EvalPlus, HumanEval, MBPP
- **Hardware**: NVIDIA RTX PRO 6000 Blackwell, ~96 GB VRAM

---

## Related Work

| Paper | Relevance |
|---|---|
| InstructGPT (Ouyang et al., 2022) | Pipeline architecture we follow |
| QLoRA (Dettmers et al., 2023) | Quantization method used in Phase 1 |
| CodeRL / PPOCoder (Le et al. 2022, Shojaee et al. 2023) | RL for code with execution-based rewards — closest to our target |
| WaveCoder / CodeAlpaca (2023–2024) | Instruction tuning on coding data, same datasets |
| HumanEval (Chen et al., 2021) · EvalPlus (2023) | Evaluation benchmarks adopted in Phase 2 |
| DPO (Rafailov et al., 2023) | Simpler PPO alternative — natural future work |

---

## Checklist

- [x] Data filtering and preparation (Alpaca + CodeAlpaca-20K)
- [x] SFT with 4-bit QLoRA on Qwen2-1.5B-Instruct
- [x] Synthetic reward model (Bradley-Terry)
- [x] PPO training with KL penalty
- [x] Phase 1 evaluation (Perplexity, ROUGE-L, BERTScore)
- [ ] Upgrade to Qwen2.5-Coder-7B-Instruct
- [ ] Construct real preference pairs (correct vs. buggy)
- [ ] Retrain reward model on real preference data
- [ ] PPO Phase 2
- [ ] HumanEval pass@1 evaluation
- [ ] MBPP pass@1 evaluation
- [ ] EvalPlus evaluation
- [ ] Final write-up and results

---

*COSC 088 — Summer 2026 Final Project · Towson University*
