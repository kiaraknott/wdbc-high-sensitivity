# WDBC High-Sensitivity, Calibrated Screening Models

This project trains **simple, transparent** models on the Wisconsin Diagnostic Breast Cancer (WDBC) dataset with a **safety-first** objective: achieve very high sensitivity (≥ 0.98) suitable for screening, and quantify the trade-offs in **precision (PPV)**, **specificity**, and **calibration** (Brier score, ECE). The pipeline compares Platt vs. isotonic calibration, includes interpretability (global importances + PDPs), and probes robustness (light noise, feature ablations). All results are reproducible from a single script.

> **TL;DR**: We don’t chase max AUC; we **target sensitivity** and show the price you pay in PPV/specificity, while keeping probabilities well-calibrated.

---

## Dataset

- **WDBC** (scikit-learn loader): 569 patients, 30 morphometric features.
- Positive class is set to **malignant** (note: scikit-learn encodes benign=1; we flip so 1=malignant).
- No PHI or IRB requirements (fully public, de-identified).

---

## Methods at a Glance

- **Models**: Logistic Regression (standardized), Random Forest, XGBoost.  
- **Evaluation**: Nested CV (outer=5 folds, inner=5 folds for tuning).  
- **Calibration**: Uncalibrated vs. Platt (sigmoid) vs. **isotonic** (CV-based).  
- **Sensitivity-targeted thresholding**: Choose the **largest** threshold on training folds with TPR ≥ 0.98, then freeze and evaluate on the outer test fold.  
- **Metrics**: AUC, AUCPR, accuracy, F1; operating-point metrics (sensitivity, specificity, PPV, NPV); **Brier** and **ECE** (10 equal-width probability bins).  
- **Interpretability**: Global feature importances; Partial Dependence for top features.  
- **Robustness**: Light Gaussian noise on salient features and single-feature ablations; measure sensitivity/PPV drop **at the same threshold**.

---

## Quickstart

> Requires Python **3.10+** (tested on standard CPU envs). If you prefer Conda, the steps are analogous.

1) **Create a virtual environment and install dependencies**
```bash
python -m venv .venv
# macOS/Linux
source .venv/bin/activate
# Windows PowerShell
. .venv/Scripts/Activate.ps1

pip install -r requirements.txt
