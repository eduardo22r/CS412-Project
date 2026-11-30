# CS412-Project

# Time-Series Anomaly Detection & Contamination Robustness Study
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/eduardo22r/CS412-Project/blob/main/CS412Project.ipynb)

## Overview & Objective
This project investigates deep representation learning for **time-series anomaly detection** using **IMPACT** framework ('mala-lab/IMPACT') evaluated on the **CT** benchmark dataset. Executed on GPU hardware in Google Colab, the study benchmarks anomaly detection accuracy across multiple randomized runs, compares performance against classical and deep learning baseline, and stress-tests model stability under increasing levels of training-set anomaly contamination.

## 🔬 Methodology & Experimental Pipeline
All experiments are implemented in [`CS412Project.ipynb`](https://github.com/eduardo22r/CS412-Project/blob/main/CS412Project.ipynb) using **Python**, **PyTorch**, and **NumPy**, alongside full project documentation in [`cs412proposalER.pdf`](https://github.com/eduardo22r/CS412-Project/blob/main/cs412proposalER.pdf) and [`CS412_Intermediate_Report.pdf`](https://github.com/eduardo22r/CS412-Project/blob/main/CS412_Intermediate_Report.pdf):

```text
CT Time-Series Dataset
 └── Preprocessing & General Split (get_data)
      ├── 1. Multi-Run IMPACT Training (5 seeds, 10 epochs, 64-dim embeddings)
      ├── 2. Baseline Model Benchmarking
      └── 3. Contamination Stress Testing (evaluating AUC degradation under label noise)
```


![CS 412 Anomaly Detection Results](ct_contamination_comparison.png)
