# Machine Learning I — Final Project: Investigation of the LightGBM Algorithm (*Light Gradient Boosting Machine*)

*[Ler em Português](README.pt-br.md)*

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/aj1no/ML1_Atividade_Final_LightGBM/blob/main/Atividade_Final_ML1_LightGBM.ipynb)
![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)
![LightGBM](https://img.shields.io/badge/LightGBM-Gradient%20Boosting-green.svg)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-Pipeline%20%2B%20CV-orange.svg)
![License](https://img.shields.io/badge/License-MIT-lightgrey.svg)

Repository for the **Final Project** of the **Machine Learning I** course, developed under **Track A (Investigation of a Machine Learning Technique)**.

---

## Academic Information

- **Institution:** FATEC Jundiaí — Faculdade de Tecnologia Deputado Ary Fossen
- **Program:** Technology in Data Science
- **Course:** Machine Learning I
- **Professor:** Prof. Me. Mateus Guilherme Fuini
- **Student:** Rodolfo Vinicius Cima Takemoto
- **Track:** Track A — Investigation of a Machine Learning Technique
- **Technique Investigated:** **LightGBM (*Light Gradient Boosting Machine*)** applied to Bank Credit Default Risk Prediction and critically compared against the supervised techniques covered in the course (*Random Forest*, *Decision Tree*, *SVM with RBF Kernel*, *K-NN*, and *Naive Bayes*).

---

## Presentation Video

▶️ **[Watch the presentation video (7 min 16 s)](video/Apresentacao_LightGBM_Rodolfo.mp4)**

---

## Project Structure (Aligned with the Assignment Rubric and ML Project Checklist)

The main notebook (`Atividade_Final_ML1_LightGBM.ipynb`) covers all **8 required sections of the rubric**:

1. **Section 1 — Introduction:** Historical motivation, purpose of **LightGBM** (Ke et al., NeurIPS 2017), and problems it addresses in heterogeneous tabular data.
2. **Section 2 — Theoretical and Mathematical Foundations:** Additive *Gradient Boosting* formulation ($`F_m(\mathbf{x}) = F_{m-1}(\mathbf{x}) + \eta \cdot h_m(\mathbf{x})`$), second-order Taylor expansion (gradients $g_i$ and Hessians $h_i$), 255-bin histogram discretization with histogram subtraction, **GOSS** (*Gradient-based One-Side Sampling*), **EFB** (*Exclusive Feature Bundling*), ***leaf-wise* (*best-first*)** vs. ***level-wise* (*depth-first*)** tree growth, and hyperparameter dictionary.
3. **Section 3 — Practical Applications and Business Problem:** Real-world industrial use cases and modeling of the **Bank Credit Default Risk problem (`N = 5,000` contracts, `22.0%` default rate)** with an asymmetric cost matrix (**FN Cost = R\$ 8,500.00** per approved defaulter vs. **FP Cost = R\$ 450.00** per good payer sent for manual credit review).
4. **Section 4 — Python Implementation (EDA, *Data Leakage* Prevention, and Baselines):** Exploratory analysis, skewness and outlier diagnostics, stratified split (`Train = 3,500`, `Validation = 750`, `Official Test = 750`) **before** preprocessing, leakage-free `ColumnTransformer` + `Pipeline` construction, and baseline comparison against `DummyClassifier`.
5. **Section 5 — Controlled Experimentation:** Three systematic experiments run via 5-fold stratified cross-validation (`StratifiedKFold`) and the validation split.
6. **Section 6 — Final Comparative Evaluation on the Official Test Set (`N = 750`):** Benchmark of 7 models across *Accuracy*, *Precision*, *Recall*, *F1-Score*, *ROC-AUC*, ROC Curves, Feature Importance, Training Time, and Total Financial Cost.
7. **Section 7 — Critical Analysis:** Strengths, operational limitations, and comparison matrix against the course algorithms.
8. **Section 8 — Conclusion and References.**

---

## Key Experimental Results

> All numbers below are generated directly by the notebook (`SEED = 42`). Different versions of `scikit-learn`/`LightGBM` may slightly affect the last decimal places and training times.

### 1. Experiment 1 — *Leaf-Wise* Complexity Control and Bias–Variance Trade-off (`5-Fold CV`)

| Configuration | `Train F1` | `Val F1 (5-Fold)` | `F1 Gap (Tr - Val)` | `Train AUC` | `Val AUC (5-Fold)` | Technical Diagnosis |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `C1 (L=3, d=2, lr=0.02)` | 0.7814 | 0.7657 ± 0.0252 | +0.0157 | 0.9594 | 0.9537 | *Underfitting* (High Bias) |
| `C2 (L=7, d=3, lr=0.05)` | 0.9031 | 0.8572 ± 0.0186 | +0.0459 | 0.9911 | 0.9803 | Conservative |
| **`C3 (L=15, d=4, lr=0.05)`** | **0.9417** | **0.8589 ± 0.0246** | **+0.0828** | **0.9969** | **0.9825** | **Highest validation F1 & AUC (`num_leaves` < 2⁴)** |
| `C4 (L=31, d=-1, lr=0.10)` | 1.0000 | 0.8565 ± 0.0218 | +0.1435 | 1.0000 | 0.9800 | LightGBM default (memorizes training set) |
| `C5 (L=63, d=-1, lr=0.15)` | 1.0000 | 0.8568 ± 0.0225 | +0.1432 | 1.0000 | 0.9795 | Memorizes training set |
| `C6 (L=127, d=-1, lr=0.25)` | 1.0000 | 0.8569 ± 0.0254 | +0.1431 | 1.0000 | 0.9798 | Memorizes training set |

From `C2` to `C6`, validation F1 ties within one standard deviation; the difference lies in the generalization *gap* — `C3` generalizes just as well without memorizing the training data.

---

### 2. Experiment 2 — Sensitivity to Feature Scaling and *Outliers* (`5-Fold CV`)

| Algorithm | `Unscaled F1` | `MinMaxScaler F1` | `StandardScaler F1` | `F1 Delta (Std − Raw)` | `Unscaled AUC` | `StandardScaler AUC` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `K-NN (n_neighbors=7)` | 0.1195 | 0.6560 | 0.8079 | **+68.84 p.p.** | 0.5824 | 0.9576 |
| `SVM (Kernel RBF, C=1)` | 0.0000 | 0.8445 | 0.8605 | **+86.05 p.p.** | 0.8938 | 0.9810 |
| `Random Forest (d=8)` | 0.8056 | 0.8056 | 0.8050 | −0.06 p.p. (invariant) | 0.9714 | 0.9714 |
| **`LightGBM (C3)`** | **0.8589** | **0.8604** | **0.8589** | **+0.00 p.p. (invariant)** | **0.9823** | **0.9825** |

---

### 3. Experiment 3 — Decision Threshold ($p^*$) Calibration by Financial Cost on Validation (`N = 750`)

**Cost = R\$ 8,500 × FN + R\$ 450 × FP**. Fine grid search (step `0.01`) identified **`p* = 0.06`**, close to the theoretical Bayes threshold (450 / 8,950 ≈ 0.05):

- **Default Threshold (`p = 0.50`):** `Precision = 0.8581` | `Recall = 0.8061` | `F1 = 0.8312` | `FN = 32` | `FP = 22` | **Cost = R\$ 281,900.00**
- **`scale_pos_weight = 3.55` (`p = 0.50`):** `Precision = 0.8063` | `Recall = 0.9333` | `F1 = 0.8652` | `FN = 11` | `FP = 37` | **Cost = R\$ 110,150.00**
- **Calibrated Threshold (`p* = 0.06`):** `Precision = 0.6074` | **`Recall = 0.9939`** | `F1 = 0.7540` | **`FN = 1`** | `FP = 106` | **Cost = R\$ 56,200.00** (**−80.06%**)

---

### 4. Final Comparative Evaluation on the Official Test Set (`N = 750`)

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC | TP | FP | FN | TN | Train (s) | Test Cost (R\$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `1. Baseline (Dummy Most Freq)` | 0.7800 | 0.0000 | 0.0000 | 0.0000 | 0.5000 | 0 | 0 | 165 | 585 | 0.013 | 1,402,500.00 |
| `2. Naive Bayes (GaussianNB)` | 0.9040 | 0.7541 | 0.8364 | 0.7931 | 0.9650 | 138 | 45 | 27 | 540 | 0.014 | 249,750.00 |
| `3. K-NN (k=7 + StandardScaler)` | 0.9160 | 0.8542 | 0.7455 | 0.7961 | 0.9598 | 123 | 21 | 42 | 564 | 0.013 | 366,450.00 |
| `4. Pruned Decision Tree (d=5)` | 0.9080 | 0.8117 | 0.7576 | 0.7837 | 0.9495 | 125 | 29 | 40 | 556 | 0.024 | 353,050.00 |
| `5. SVM (Kernel RBF, C=1.0)` | 0.9400 | 0.8896 | 0.8303 | 0.8589 | **0.9814** | 137 | 17 | 28 | 568 | 0.607 | 245,650.00 |
| `6. Random Forest (Bagging 160 trees)` | 0.9160 | 0.8400 | 0.7636 | 0.8000 | 0.9695 | 126 | 24 | 39 | 561 | 0.278 | 342,300.00 |
| **`7. LightGBM C3 (p = 0.50)`** | **0.9413** | **0.9007** | 0.8242 | **0.8608** | 0.9808 | 136 | 15 | 29 | 570 | 0.089 | 253,250.00 |
| **`8. LightGBM C3 (p* = 0.06)`** | 0.8400 | 0.5801 | **0.9879** | 0.7309 | 0.9808 | 163 | 118 | 2 | 467 | 0.089 | **70,100.00** |

At the default threshold, LightGBM and RBF SVM tie in practice (differences of 1–2 clients), with LightGBM training ≈ 7× faster. With the cost-calibrated threshold, LightGBM reduces test loss by 72.3% compared to its own default threshold.

---

## Repository Structure

```text
ML1_Atividade_Final_LightGBM/
├── Atividade_Final_ML1_LightGBM.ipynb   # Full notebook with 8 sections, 3 experiments, charts, and analyses
├── README.md                            # Academic documentation and summary of results (English)
├── README.pt-br.md                      # Academic documentation and summary of results (Portuguese)
├── video/
│   └── Apresentacao_LightGBM_Rodolfo.mp4  # Presentation video (7 min 16 s)
├── LICENSE                              # MIT License
└── .gitignore                           # Git ignore rules
```

---

## How to Run

1. Click the **Open in Colab** badge at the top of this README to open and run the notebook directly in Google Colab.
2. Or run it locally in a Python 3.10+ environment:
   ```bash
   pip install numpy pandas scikit-learn lightgbm matplotlib seaborn jupyter
   jupyter notebook Atividade_Final_ML1_LightGBM.ipynb
   ```
