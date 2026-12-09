# Seed2Trans

A framework for instruction data scaling, refinement, and quality-aware fine-tuning for low-resource machine translation with large language models (LLMs).

## Overview

The framework consists of three stages:

- **Scaling Instruction Data:** Expands a small set of seed sentences into diverse translation instruction instances through generation and filtering.
- **Refining Instruction Data:** Enriches source inputs, regenerates target translations, and refines instructions to improve contextual richness and semantic consistency.
- **Scoring and Weighted Fine-Tuning:** Evaluates instruction, input, and output quality separately and incorporates quality scores into weighted LoRA fine-tuning.

## Instruction Datasets

The `data/` directory contains approximately 5,000 instruction instances for each of eight Chinese-to-X translation directions.

| Language | Direction | Instances |
|---|---|---:|
| Persian | zh-fa | 5,000 |
| Hebrew | zh-he | 5,000 |
| Vietnamese | zh-vi | 5,000 |
| Indonesian | zh-id | 5,000 |
| Bengali | zh-bn | 5,000 |
| Urdu | zh-ur | 5,000 |
| Uyghur | zh-ug | 5,000 |
| Tibetan | zh-bo | 5,000 |
| **Total** | **8 directions** | **40,000** |

For the compressed Tibetan dataset, extract it using:

```bash
gzip -dk data/zh_bo.json.gz
```

## Implementation

| Script | Description |
|---|---|
| `self_instruct_zh_ug.py` | Instruction data scaling |
| `refine_zh_ug_input.py` | Source input refinement |
| `refine_zh_ug_instruction.py` | Instruction refinement |
| `score_instruction_quality.py` | Component-wise quality scoring |
| `finetune_weighted_lora.py` | Score-guided weighted LoRA fine-tuning |
| `model_path_config.py` | Model path configuration |

The Chinese-to-Uyghur scripts provide representative implementations of the data construction pipeline.

## Usage

Model checkpoints are supplied through local paths using command-line arguments or environment variables. Configure the appropriate model paths and experimental settings before running the scripts.

The datasets and implementation are intended to support research and reproducibility in low-resource machine translation.
