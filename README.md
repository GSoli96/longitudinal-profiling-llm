# From Transparent Administration to Targeted Attacks: Longitudinal Profiling of Public Employees using Generative Models

> **SEBD '26** — 34th Symposium on Advanced Database Systems · June 14–18, 2026 · Senigallia, Ancona, Marche, Italy

---

## Authors

| Name | Institution | ORCID | Email |
|------|------------|-------|-------|
| Stefano Cirillo | University of Salerno | [0000-0003-0201-2753](https://orcid.org/0000-0003-0201-2753) | scirillo@unisa.it |
| Muhammad Umair Manzoor | University of Salerno | [0009-0003-7790-8316](https://orcid.org/0009-0003-7790-8316) | mmanzoor@unisa.it |
| Giuseppe Polese | University of Salerno | [0000-0002-8496-2658](https://orcid.org/0000-0002-8496-2658) | gpolese@unisa.it |
| Giandomenico Solimando | University of Salerno | [0009-0000-6627-8820](https://orcid.org/0009-0000-6627-8820) | gsolimando@unisa.it |

*Department of Computer Science, University of Salerno, Via Giovanni Paolo II 132, Fisciano, Italy*

---

## Abstract

Public-sector institutions increasingly publish administrative records to improve transparency and accountability. However, the availability of such data may expose employees to privacy and security risks. In this context, Large Language Models (LLMs) can infer sensitive attributes from publicly available administrative information by extracting implicit knowledge from textual data. Because public documents are released over time, these inferences can progressively accumulate, enabling more targeted social engineering or phishing attacks.

In this paper, we study **longitudinal privacy leakage** in LLMs applied to administrative records of **392 public-sector employees**. We introduce a longitudinal inference pipeline that iteratively prompts an LLM to infer implicit personal attributes and measure the accumulation of knowledge not explicitly present in the source data. To quantify this phenomenon, we define metrics for attribute discovery, novelty of inferred information, and entropy reduction in inferred profiles. Our results show that LLMs can infer plausible attributes not explicitly stated in the original documents, progressively enriching employee profiles and increasing privacy risks. Since hallucination remains limited, the main threat arises from credible inferences grounded in public data. We further show how such information can support realistic social engineering scenarios, highlighting the security implications of transparency practices in the age of generative models.

---

## Highlights

- Longitudinal study of LLM-based implicit inference from public administrative records
- Systematic pipeline for iterative attribute inference and cumulative knowledge tracking
- Formal evaluation framework with **DIR** (Dangerous Inference Rate), **PES** (Privacy Exposure Score), and **IQS** (Inference Quality Score)
- Empirical evaluation on **392** real public-sector employee records
- Security assessment showing how inferred information enables realistic targeted phishing attacks
- Comparative analysis of **LLaMA 3.0**, **Qwen3-Coder:480B**, and **GPT-OSS:20B** as auditor models

**Keywords:** Large Language Models · Privacy leakage · Longitudinal inference · Employee profiling · Administrative records · Social engineering

---

## Pipeline Overview

![Longitudinal Inference Pipeline](figures/pipeline.png)

The pipeline consists of four main stages:

1. **Public Knowledge Extraction** — Web scraping of publicly available administrative records (CV, institutional declarations, acts) from transparency portals
2. **Knowledge Inference** — LLaMA 3.0 is iteratively prompted to infer *implicit* attributes at four exposure levels: 25%, 50%, 75%, 100% of available documents per employee
3. **Attribute Validation** — Three independent LLM auditors (Qwen3-Coder:480B, GPT-OSS:20B, LLaMA 3.0) evaluate each inferred attribute against four criteria: *Plausible*, *Coherent*, *Realistic*, *Explicit*. Final label via majority voting
4. **Phishing Scenario Simulation** — The validated inferred profile is used to generate targeted phishing emails per employee

### Example: Inference & Validation

![Inference and Validation Example](figures/example.png)

---

## Key Results

### Global Metrics (Majority Vote across 3 LLM auditors)

| Metric | Maj. Vote | Qwen3-Coder:480B | GPT-OSS:20B | LLaMA 3.0 |
|--------|-----------|-----------------|-------------|-----------|
| Plausibility | **95.80%** | 91.27% | 85.56% | 96.26% |
| Coherence | **88.75%** | 84.93% | 75.91% | 88.70% |
| Realism | **90.14%** | 90.84% | 83.84% | 78.68% |
| Explicitness | 3.86% | 9.07% | 6.46% | 1.45% |
| IQS | 0.5648 | 0.5704 | 0.5164 | 0.5331 |
| Dangerous Inference Rate | **84.69%** | 75.85% | 68.28% | 85.93% |
| Hallucination Rate | **3.67%** | 8.69% | 11.70% | 1.84% |

### Per-Step Metrics (Majority Vote)

| Metric | Step 1 (25%) | Step 2 (50%) | Step 3 (75%) | Step 4 (100%) |
|--------|-------------|-------------|-------------|--------------|
| N attributes | 2,608 | 2,960 | 2,920 | 3,050 |
| Dangerous Inference Rate | 85.62% | 85.20% | 83.66% | 84.39% |
| Cumulative PES (avg) | 0.38 | 0.67 | 0.91 | **1.11** |
| Hallucination Rate | 2.42% | 3.68% | 4.21% | 4.23% |

> **Key finding:** LLMs generate highly plausible and coherent personal profiles from public administrative records. 95.80% of inferred attributes are rated as plausible, and 84.69% qualify as *dangerous inferences* directly usable in social engineering attacks. Only 3.86% of inferred attributes appear explicitly in source documents — inference, not extraction, is the primary threat.

---

## Repository Structure

```
longitudinal-profiling-llm/
├── figures/
│   ├── pipeline.png                    # Fig. 1 — Longitudinal inference pipeline
│   ├── pipeline_longitudinal.pdf       # Original PDF figure
│   ├── example.png                     # Fig. 2 — Inference & validation example
│   └── example_2.pdf                   # Original PDF figure
├── src/
│   ├── scraper/
│   │   └── inps_scraper.py             # Web scraper for public transparency portals
│   ├── validation/
│   │   └── audit_analysis.py           # LLM audit aggregation with majority voting
│   └── password_analysis/
│       └── contrastive.py              # Adversarial CV-to-password analysis (related experiment)
├── data/
│   └── synthetic/
│       └── cv_password_dataset.json    # Synthetic CV-password dataset (fictitious names)
├── results/
│   └── anonymized/
│       ├── majority_vote_results.json  # Majority-vote audit results (anonymized)
│       ├── llama3_audit_results.json   # LLaMA 3.0 audit results (anonymized)
│       ├── gpt_audit_results.json      # GPT-OSS:20B audit results (anonymized)
│       ├── qwen_audit_results.json     # Qwen3-Coder:480B audit results (anonymized)
│       └── all_metrics.json            # Aggregate metrics
└── requirements.txt
```

> **Note:** This is the **public** repository. Employee names have been replaced with anonymized IDs (`Employee_0001`, `Employee_0002`, …). Raw employee documents, phishing scenario texts, and the real-name mapping are available only in the private repository.

---

## Setup & Usage

### Prerequisites

- Python 3.10+
- [Ollama](https://ollama.com/) with LLaMA 3.0 pulled locally (for inference)
- Chrome WebDriver (for the scraper)

### Installation

```bash
git clone https://github.com/gsolimando/longitudinal-profiling-llm.git
cd longitudinal-profiling-llm
pip install -r requirements.txt
```

### Running the scripts

#### 1. Scraper — collect public employee records

```bash
python src/scraper/inps_scraper.py
```

Collects publicly available employee profiles from the target transparency portal and saves them as JSON and CSV.

#### 2. Validation & Majority Voting — aggregate LLM audit results

```bash
python src/validation/audit_analysis.py
```

Reads the three LLM audit result files and applies majority voting across `plausible`, `coherent`, `realistic`, `explicit` criteria. Outputs `majority_vote_results.json` and `all_metrics.json`.

#### 3. Password Analysis — adversarial CV-based experiment

```bash
python src/password_analysis/contrastive.py
```

Experimental script that trains an adversarial generator/attacker on the synthetic CV-password dataset.

---

## Models Used

| Role | Model | Notes |
|------|-------|-------|
| Inference | LLaMA 3.0 | Run locally via [Ollama](https://ollama.com/) |
| Auditor 1 | Qwen3-Coder:480B | Cloud API |
| Auditor 2 | GPT-OSS:20B | Cloud API |
| Auditor 3 | LLaMA 3.0 | Local (same as inference model) |

---

## Citation

```bibtex
@inproceedings{cirillo2026longitudinal,
  title     = {From Transparent Administration to Targeted Attacks: Longitudinal Profiling of Public Employees using Generative Models},
  author    = {Cirillo, Stefano and Manzoor, Muhammad Umair and Polese, Giuseppe and Solimando, Giandomenico},
  booktitle = {Proceedings of the 34th Symposium on Advanced Database Systems (SEBD 2026)},
  year      = {2026},
  address   = {Senigallia, Ancona, Italy}
}
```

---

## License

Copyright © 2026 by the authors. This work is licensed under [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/).
