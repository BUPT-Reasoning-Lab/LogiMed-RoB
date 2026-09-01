<div align="center">
  <img src="assets/logo.svg" alt="LogiMed-RoB logo" width="112" />

  # LogiMed-RoB

  **Can LLMs Follow Medical Expert Logic?**<br />
  A Benchmark for Hierarchical Logical Consistency in Risk-of-Bias Assessment

  [![Project Page](https://img.shields.io/badge/Project-Page-315C73?style=flat-square)](https://bupt-reasoning-lab.github.io/LogiMed-RoB/)
  [![Hugging Face Dataset](https://img.shields.io/badge/Hugging%20Face-Dataset-FFD21E?style=flat-square&logo=huggingface&logoColor=black)](https://huggingface.co/datasets/BUPT-Reasoning-Lab/LogiMed-RoB)
  [![Python](https://img.shields.io/badge/Python-%E2%89%A53.10-3776AB?style=flat-square&logo=python&logoColor=white)](pyproject.toml)
  [![License: MIT](https://img.shields.io/badge/Code-MIT-2E8B57?style=flat-square)](LICENSE)
</div>

## Overview

LogiMed-RoB evaluates whether large language models follow the hierarchical expert logic used in clinical Risk-of-Bias (RoB) assessment—not merely whether they predict the final label. The benchmark contains **860 randomized controlled trials (RCTs)** and **14,820 structured queries** across two complementary tracks.

<p align="center">
  <img src="assets/benchmark-overview.png" alt="LogiMed-RoB data curation and hierarchical logical consistency framework" width="100%" />
</p>

The **Hierarchical Logical Consistency (HLC)** framework audits four reasoning levels:

| Level | Metric | Question |
|---|---|---|
| Atomic consistency | Condition-Aware Ratio (CAR) | Does the model respect conditional branches in RoB 2.0 signaling questions? |
| Domain consistency | Logical Fidelity (LF) | Does its domain label agree with the symbolic decision map applied to its own answers? |
| Aggregation consistency | Verification Rate (VR) | Does its overall label obey the RoB 2.0 worst-of principle? |
| Evidential faithfulness | Blind Guess Rate (BGR), Reasoning Failure Rate (RFR) | Is the decision supported by the evidence, and is correct evidence reasoned over correctly? |

## Benchmark at a glance

| | Track A: RoB 2.0 | Track B: RoB 1.0 |
|---|---:|---:|
| Primary focus | Hierarchical logic alignment | Evidential grounding |
| RCTs | 201 | 659 |
| Evaluation items | 626 | 1,048 |
| Structured queries | 13,772 | 1,048 |
| Source allocation | Cochrane (467) + Figshare (159) | ROBIN (713) + RoBBR (335) |
| Primary data files | `RCT_ROB2_final_dataset.json` | `ssr_dataset_merged.json` |

Gold labels originate from established RoB resources and are checked by medical experts. See the paper for the complete collection, annotation, and quality-control protocol.

The released benchmark is available on [Hugging Face](https://huggingface.co/datasets/BUPT-Reasoning-Lab/LogiMed-RoB).

## Key findings

- **Error compounding:** strong step-wise accuracy does not guarantee a valid complete reasoning chain. The best atomic score reaches 98.88%, while complete end-to-end consistency falls to 45.13%; several open-weight models approach 0%.
- **Domain-specific fragility:** performance varies substantially across the five RoB 2.0 domains, revealing weaknesses hidden by aggregate scores.
- **Evidence–decision decoupling:** models can reach correct labels with weak evidence or fail despite retrieving high-quality evidence.

| Error compounding | Evidence–decision gap |
|---|---|
| <img src="assets/error-compounding.png" alt="Step-wise and complete consistency across models" width="100%" /> | <img src="assets/evidence-decision-gap.png" alt="Blind Guess Rate and Reasoning Failure Rate across models" width="100%" /> |

## Installation

Requirements: Python 3.10 or later and [`uv`](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/BUPT-Reasoning-Lab/LogiMed-RoB.git
cd LogiMed-RoB
uv sync
```

## Model configuration

Copy the configuration template and add credentials for the OpenAI-compatible endpoints you intend to evaluate:

```bash
cp model_config_template.json model_config.json
```

```json
{
  "models": {
    "openai/gpt-5.1": {
      "api_key": "your-api-key-here",
      "base_url": "https://openrouter.ai/api/v1",
      "model": "openai/gpt-5.1"
    }
  }
}
```

`model_config.json`, logs, PID files, and generated runtime artifacts are excluded from version control. Never commit real API credentials.

## Reproducing the evaluation

List one model identifier per line in `models.txt`, then run the two-stage pipeline.

### 1. Generate model outputs

```bash
./auto_generate.sh

# Optional chain-of-thought mode
MODE=cot ./auto_generate.sh

# Optional worker limit
WORKER=4 ./auto_generate.sh
```

This launches RoB 2.0 assessment and evidence extraction. Logs are written to `logs/`; `./auto_stop_generate.sh` stops active generation jobs.

### 2. Compute consistency metrics

```bash
./auto_evaluate.sh

# Evaluate chain-of-thought outputs
MODE=cot ./auto_evaluate.sh
```

Individual metrics can also be run directly:

```bash
uv run python evaluate/evaluate_atomic_consistency.py \
  --model-name "openai/gpt-5.1" --mode default

uv run python evaluate/evaluate_domain_consistency.py \
  --model-name "openai/gpt-5.1" --mode default

uv run python evaluate/evaluate_aggregation_consistency.py \
  --model-name "openai/gpt-5.1" --mode default

uv run python evaluate/evaluate_evidence_result.py \
  --model-name "openai/gpt-5.1" --mode default
```

For the CRAG + CoT ablation, use `./auto_generate_ablation.sh` followed by `./auto_check_ablation.sh`.

## Repository layout

```text
LogiMed-RoB/
├── assets/                  # Camera-ready paper, figures, and project artwork
├── bias_assessment/         # RoB inference logic, entities, and prompt templates
├── data/                    # Released Track A and Track B datasets
├── data_process/            # Dataset construction and format conversion
├── evaluate/                # Metrics, statistical analyses, and plotting scripts
├── utils/                   # OpenAI-compatible model client
├── auto_generate.sh         # Batch inference launcher
├── auto_evaluate.sh         # Batch metric computation
├── model_config_template.json
├── models.txt
└── pyproject.toml
```

## Authors

- Jiayu Huang — Beijing University of Posts and Telecommunications
- Zichen Tang — Beijing University of Posts and Telecommunications
- Qianhui Ling — Beijing Anzhen Hospital, Capital Medical University
- Zemin Kuang — Beijing Anzhen Hospital, Capital Medical University
- Haihong E — Beijing University of Posts and Telecommunications

Corresponding authors: Zemin Kuang (`kzmkk@foxmail.com`) and Haihong E (`ehaihong@bupt.edu.cn`).

## AI Assistant Disclosure

In accordance with the ACL Rolling Review (ARR) Responsible NLP Checklist (item E1), we disclose the following use of AI assistants in the development of this benchmark:

- **Code development**: AI assistants (GitHub Copilot, Claude) were used for boilerplate code generation, debugging assistance, and documentation formatting. All AI-generated code was reviewed and verified by human authors.
- **Data annotation**: **Zero AI-generated pseudo-labels were used** in the construction of LogiMed-RoB. All gold-standard labels in Track A derive from Cochrane systematic reviews and peer-reviewed publications, validated by licensed physicians on the author team. All Track B labels derive from the original ROBIN and RoBBR human annotations, with 20% manually re-verified by medical annotators.
- **Paper writing**: AI assistants were used for grammar checking and phrasing suggestions. All scientific content, experimental design, analysis, and conclusions are the original work of the authors.

## Citation

```bibtex
@misc{huang2026logimedrob,
  title  = {Can LLMs Follow Medical Expert Logic? A Benchmark for Hierarchical Logical Consistency in Risk-of-Bias Assessment},
  author = {Huang, Jiayu and Tang, Zichen and Ling, Qianhui and Kuang, Zemin and E, Haihong},
  year   = {2026},
  url    = {https://github.com/BUPT-Reasoning-Lab/LogiMed-RoB}
}
```

## Responsible use and licensing

Gold annotations were not generated as LLM pseudo-labels. The repository is intended for research on model evaluation and clinical reasoning, not for autonomous clinical decision-making.

The **code** is released under the [MIT License](LICENSE). The datasets incorporate material derived from Cochrane Library, Figshare, ROBIN, and RoBBR; use and redistribution of those records remain subject to the terms of their original sources. See the paper for provenance details.
