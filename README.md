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

## 📊 Experimental Results & Key Takeaways
Across 5 independent runs on the **CT** dataset (`--setting general`), the IMPACT pipeline achieved strong, consistent Area Under the ROC Curve (**AUC**) scores with rapid GPU execution:

| Run | Random Seed | Training Loss (Final) | Runtime | Test AUC |
| :--- | :---: | :---: | :---: | :---: |
| Run 1 | `42` | 1.9548 | 11.80s | 0.9226 |
| Run 2 | `43` | 1.6989 | 3.61s | 0.9268 |
| Run 3 | `44` | 1.9451 | 3.60s | 0.9076 |
| Run 4 | `45` | 1.6838 | 3.39s | **0.9289** |
| Run 5 | `46` | 1.6135 | 3.36s | 0.9013 |
| **Average ± Std** | — | — | **5.15s ± 3.33s** | **0.9174 ± 0.0110** |

- **High Detection Accuracy:** Achieved a mean **0.9174 AUC** (peaking at **0.9289 AUC**) with low cross-run variance (`±0.0110`), demonstrating reliable separation between normal and anomalous time-series sequences.
- **Contamination Robustness:** As illustrated in the comparison plot above, while MLP Autoencoder and Isolation Forest degrade monotonically as unlabeled training anomalies increase (0% to 10%), IMPACT uniquely gains +5.64% AUC-ROC (0.6700 → 0.7264) by flipping detected contaminants into positive supervision.
