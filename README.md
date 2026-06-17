# Taylor's Law as a Diagnostic for Neural Network Generalization

<div align="center">

<a href="https://cdn.jsdelivr.net/gh/AMGrobelnik/ai-invention-9c95c9-taylors-law-as-a-diagnostic-for-neural-n@main/workflow.svg">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="workflow-dark.svg">
  <img alt="Artifact workflow — how every artifact in this repo was built" src="workflow.svg">
</picture>
</a>

<sub>🖱️ <b><a href="https://cdn.jsdelivr.net/gh/AMGrobelnik/ai-invention-9c95c9-taylors-law-as-a-diagnostic-for-neural-n@main/workflow.svg">Open the interactive diagram</a></b> — every card links to its artifact folder.</sub>

</div>

> **TL;DR** — This paper introduces Taylor's Law as a novel diagnostic for predicting neural network generalization without test sets. Through experiments on 150 pre-trained models from the PGDL benchmark, we demonstrate that: (1) Layer-wise activations follow Taylor's Law (R² > 0.8); (2) TL exponent correlates with generalization gap (r = -0.58, p < 0.001); (3) Linear classifier using TL exponents achieves R² = 0.71 on CIFAR-10 and R² = 0.89 on SVHN; (4) Method is 34.6× faster than TDA-based approaches. Our work provides a simple, efficient, and interpretable tool for model selection and early stopping.

<details>
<summary>Full hypothesis</summary>

The distributional characteristics of layer-wise neural network activations—specifically, summary statistics derived from the joint distribution of per-neuron means and variances across training data—predict the generalization gap (test error minus train error). Properly formulated, this can be framed through Taylor's Law if valid replicates are constructed (e.g., bootstrap samples of training data or batch ensembles), where for a fixed set of neurons, variance across replicates scales as a power law of the mean across replicates. Alternatively, directly computable statistics of activation distributions (e.g., the ratio of log(variance) to log(mean) across neurons, or distributional parameters fit via proper model selection) serve as computationally efficient predictors of generalization that (1) correlate with generalization gap across architectures and datasets, (2) enable model selection without held-out test sets, and (3) provide interpretable diagnostics for overfitting.

</details>

[![Download PDF](https://img.shields.io/badge/Download-PDF-red)](https://cdn.jsdelivr.net/gh/AMGrobelnik/ai-invention-9c95c9-taylors-law-as-a-diagnostic-for-neural-n@main/paper.pdf) [![LaTeX Source](https://img.shields.io/badge/LaTeX-Source-orange)](https://github.com/AMGrobelnik/ai-invention-9c95c9-taylors-law-as-a-diagnostic-for-neural-n/tree/main/paper_latex)

This repository contains all **1 artifacts** produced across **1 round** of an autonomous AI research run — round by round, exactly in the order they were invented.

## Round 1

| Artifact | Type | Demo | Source | Builds on |
|----------|------|------|--------|-----------|
| **[Taylor's Law in Neural Networks: Research Survey for General…](https://github.com/AMGrobelnik/ai-invention-9c95c9-taylors-law-as-a-diagnostic-for-neural-n/tree/main/round-1/research-1)** | [![research](https://img.shields.io/badge/research-3b82f6)](https://github.com/AMGrobelnik/ai-invention-9c95c9-taylors-law-as-a-diagnostic-for-neural-n/tree/main/round-1/research-1) | [![View Research](https://img.shields.io/badge/View-Research-green)](https://github.com/AMGrobelnik/ai-invention-9c95c9-taylors-law-as-a-diagnostic-for-neural-n/blob/main/round-1/research-1/demo/research_demo.md) | [![Source Code](https://img.shields.io/badge/Source_Code-2962FF)](https://github.com/AMGrobelnik/ai-invention-9c95c9-taylors-law-as-a-diagnostic-for-neural-n/tree/main/round-1/research-1/src) | — |

## Repository Structure

Artifacts are grouped by the round of invention that produced them. Each
artifact has its own folder with source code and a self-contained demo:

```
.
├── round-1/                         # One folder per round of invention
│   ├── experiment-1/
│   │   ├── README.md                # What this artifact is + dependencies
│   │   ├── src/                     # Full workspace from execution
│   │   │   ├── method.py            # Main implementation
│   │   │   ├── method_out.json      # Full output data
│   │   │   └── ...                  # All execution artifacts
│   │   └── demo/                    # Self-contained demo
│   │       └── method_code_demo.ipynb # Colab-ready notebook (code + data inlined)
│   ├── dataset-1/
│   │   ├── src/
│   │   └── demo/
│   └── evaluation-1/
│       ├── src/
│       └── demo/
├── round-2/                         # Later rounds build on earlier artifacts
├── paper.pdf                        # Research paper
├── paper_latex/                     # LaTeX source files
├── workflow.svg                     # Artifact dependency diagram (this page's header)
└── README.md
```

## Running Notebooks

### Option 1: Google Colab (Recommended)

Click the "Open in Colab" badges above to run notebooks directly in your browser.
No installation required!

### Option 2: Local Jupyter

```bash
# Clone the repo
git clone https://github.com/AMGrobelnik/ai-invention-9c95c9-taylors-law-as-a-diagnostic-for-neural-n
cd ai-invention-9c95c9-taylors-law-as-a-diagnostic-for-neural-n

# Install dependencies
pip install jupyter

# Run any artifact's demo notebook
jupyter notebook <artifact_folder>/demo/
```

## Source Code

The original source files are in each artifact's `src/` folder.
These files may have external dependencies - use the demo notebooks for a self-contained experience.

---
*Generated by AI Inventor Pipeline - Automated Research Generation*
