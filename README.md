# From Seeds to Translation: Scaling, Refining, and Scoring Instructions for LLM-Based Machine Translation in Low-Resource Settings

This anonymous repository provides the instruction datasets and implementation accompanying our paper on low-resource machine translation.

## Overview

The framework follows three stages: **instruction scaling**, **instruction refinement**, and **quality scoring with weighted LoRA fine-tuning**.

The `data/` directory contains approximately 5,000 instruction examples for each of eight Chinese-to-X directions: Uyghur, Tibetan, Persian, Hebrew, Urdu, Bengali, Vietnamese, and Indonesian. The Python scripts implement the data construction and training pipeline.

## Usage

Model checkpoints are supplied through local paths using command-line arguments or environment variables, rather than being specified in the code. Run each script with the appropriate paths and settings for your environment.

For the compressed Tibetan dataset, extract it with:

```bash
gzip -dk data/zh_bo.json.gz
```

The released materials are intended for research and reproducibility.
