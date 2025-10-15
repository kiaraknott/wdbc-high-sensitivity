import os
import json
import math
import warnings
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import StratifiedKFold, GridSearchCV, cross_val_predict
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    accuracy_score,
    f1_score,
    precision_recall_curve,
    roc_curve,
    confusion_matrix,
    brier_score_loss,
)
from sklearn.calibration import calibration_curve, CalibratedClassifierCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance

from xgboost import XGBClassifier

try:
    import shap  # optional on Py3.14
    HAVE_SHAP = True
except Exception:
    HAVE_SHAP = False

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns


RANDOM_STATE = 42
TARGET_SENSITIVITY = 0.98
N_OUTER_FOLDS = 5
N_INNER_FOLDS = 5
N_ECE_BINS = 10


def ensure_output_dirs() -> Dict[str, str]:
    base = os.path.dirname(os.path.abspath(__file__))
    outputs_dir = os.path.join(base, "outputs")
    plots_dir = os.path.join(outputs_dir, "plots")
    metrics_dir = os.path.join(outputs_dir, "metrics")
    models_dir = os.path.join(outputs_dir, "models")
    reports_dir = os.path.join(base, "reports")
    for d in [outputs_dir, plots_dir, metrics_dir, models_dir, reports_dir]:
        os.makedirs(d, exist_ok=True)
    return {
        "base": base,
        "outputs": outputs_dir,
        "plots": plots_dir,
        "metrics": metrics_dir,
        "models": models_dir,
        "reports": reports_dir,
    }


def load_wdbc() -> Tuple[pd.DataFrame, pd.Series]:
    ds = load_breast_cancer()
    X = pd.DataFrame(ds.data, columns=ds.feature_names)
    # 0 = malignant, 1 = benign in sklearn; flip so positive = malignant
    y_original = pd.Series(ds.target, name="target")
    y = (1 - y_original).astype(int)
    return X, y


def build_models() -> Dict[str, Pipeline]:
    lr = Pipeline([
        ("scaler", StandardScaler()),
        (
            "clf",
            LogisticRegression(
                solver="liblinear",
                max_iter=2000,
                class_weight="balanced",
                random_state=RANDOM_STATE,
            ),
        ),
    ])

    rf = RandomForestClassifier(
        n_estimators=300,
        max_depth=None,
        min_samples_leaf=1,
        n_jobs=-1,
        class_weight="balanced_subsample",
        random_state=RANDOM_STATE,
    )

    xgb = XGBClassifier(
        n_estimators=500,
        learning_rate=0.05,
        max_depth=3,
        subsample=0.9,
        colsample_bytree=0.9,
        reg_lambda=1.0,
        eval_metric="logloss",
        n_jobs=1,
        random_state=RANDOM_STATE,
        tree_method="hist",
        use_label_encoder=False,
    )

    return {
        "logreg": lr,
        "rf": rf,
        "xgb": xgb,
    }


def build_param_grids() -> Dict[str, Dict]:
    return {
        "logreg": {
            "clf__C": [0.1, 0.5, 1.0, 2.0, 5.0],
            "clf__penalty": ["l1", "l2"],
        },
        "rf": {
            "n_estimators": [200, 400, 800],
            "max_depth": [None, 3, 5, 10],
            "min_samples_leaf": [1, 2, 4],
        },
        "xgb": {
            "n_estimators": [300, 600, 900],
            "max_depth": [2, 3, 4],
            "learning_rate": [0.03, 0.05, 0.1],
            "subsample": [0.8, 1.0],
            "colsample_bytree": [0.8, 1.0],
            "reg_lambda": [0.0, 1.0, 3.0],
        },
    }


def grid_search_auc(model, param_grid, X, y):
    inner_cv = StratifiedKFold(n_splits=N_INNER_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    gs = GridSearchCV(
        estimator=model,
        param_grid=param_grid,
        scoring="roc_auc",
        cv=inner_cv,
        n_jobs=1,
        refit=True,
        return_train_score=False,
    )
    gs.fit(X, y)
    return gs.best_estimator_, gs.best_params_, gs.cv_results_


def expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = N_ECE_BINS) -> float:
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    indices = np.digitize(y_prob, bins) - 1
    ece = 0.0
    total = len(y_true)
    for b in range(n_bins):
        mask = indices == b
        if not np.any(mask):
            continue
        conf = y_prob[mask].mean()
        acc = y_true[mask].mean()
        ece += (np.sum(mask) / total) * abs(acc - conf)
    return float(ece)


def choose_threshold_for_target_sensitivity(y_true: np.ndarray, y_prob: np.ndarray, target: float) -> float:
    fpr, tpr, thresholds = roc_curve(y_true, y_prob)
    valid = np.where(tpr >= target)[0]
    if len(valid) == 0:
        idx = int(np.argmax(tpr))
        return float(thresholds[idx])
    chosen = float(np.max(thresholds[valid]))
    chosen = max(0.0, min(1.0, chosen))
    return chosen


def compute_confusion_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    sensitivity = tp / (tp + fn) if (tp + fn) else 0.0
    specificity = tn / (tn + fp) if (tn + fp) else 0.0
    ppv = tp / (tp + fp) if (tp + fp) else 0.0
    npv = tn / (tn + fn) if (tn + fn) else 0.0
    return {
        "sensitivity": sensitivity,
        "specificity": specificity,
        "ppv": ppv,
        "npv": npv,
    }


def compute_all_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float) -> Dict[str, float]:
    y_pred = (y_prob >= threshold).astype(int)
    auc = roc_auc_score(y_true, y_prob)
    aucpr = average_precision_score(y_true, y_prob)
    acc = accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)
    brier = brier_score_loss(y_true, y_prob)
    ece = expected_calibration_error(y_true, y_prob, n_bins=N_ECE_BINS)
    cm = compute_confusion_metrics(y_true, y_pred)
    return {
        "AUC": auc,
        "AUCPR": aucpr,
        "accuracy": acc,
        "F1": f1,
        "Brier": brier,
        "ECE": ece,
        **cm,
    }


def reliability_plot(y_true: np.ndarray, y_prob: np.ndarray, title: str, out_path: str):
    prob_true, prob_pred = calibration_curve(y_true, y_prob, n_bins=N_ECE_BINS, strategy="uniform")
    plt.figure(figsize=(4.8, 4.8))
    plt.plot(prob_pred, prob_true, marker="o", label="Observed")
    plt.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Perfect")
    plt.xlabel("Predicted probability")
    plt.ylabel("Observed frequency")
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def plot_roc_pr_ppv_vs_sens(y_true: np.ndarray, y_prob: np.ndarray, label: str, out_dir: str):
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    prec, rec, _ = precision_recall_curve(y_true, y_prob)
    thresholds = np.unique(np.sort(y_prob))
    ppv_list, sens_list = [], []
    for thr in thresholds:
        pred = (y_prob >= thr).astype(int)
        cm = compute_confusion_metrics(y_true, pred)
        ppv_list.append(cm["ppv"])
        sens_list.append(cm["sensitivity"])

    plt.figure(figsize=(5.2, 4.2))
    plt.plot(fpr, tpr, label=f"ROC AUC={roc_auc_score(y_true, y_prob):.3f}")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(f"ROC - {label}")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, f"roc_{label}.png"), dpi=150)
    plt.close()

    plt.figure(figsize=(5.2, 4.2))
    plt.plot(rec, prec)
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title(f"PR - {label}")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, f"pr_{label}.png"), dpi=150)
    plt.close()

    plt.figure(figsize=(5.2, 4.2))
    plt.plot(sens_list, ppv_list)
    plt.xlabel("Sensitivity")
    plt.ylabel("PPV")
    plt.title(f"PPV vs Sensitivity - {label}")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, f"ppv_vs_sens_{label}.png"), dpi=150)
    plt.close()


def get_shap_importances(model, X_train: pd.DataFrame) -> pd.Series:
    if not HAVE_SHAP:
        raise RuntimeError("SHAP not available")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if isinstance(model, (RandomForestClassifier, XGBClassifier)):
            explainer = shap.TreeExplainer(model)
            values = explainer.shap_values(X_train)
            if isinstance(values, list):
                vals = values[1]
            else:
                vals = values
        elif isinstance(model, Pipeline) and isinstance(model.named_steps.get("clf"), LogisticRegression):
            scaler = model.named_steps["scaler"]
            clf = model.named_steps["clf"]
            Xs = scaler.transform(X_train)
            linear_explainer = shap.LinearExplainer(clf, Xs)
            vals = linear_explainer.shap_values(Xs)
        else:
            f = model.predict_proba
            background = shap.kmeans(X_train, 20)
            explainer = shap.KernelExplainer(f, background)
            vals = explainer.shap_values(X_train, nsamples=100)
    mean_abs = np.mean(np.abs(vals), axis=0)
    return pd.Series(mean_abs, index=X_train.columns).sort_values(ascending=False)


def plot_pdp(model, X: pd.DataFrame, features: List[str], out_dir: str, label: str):
    try:
        from sklearn.inspection import PartialDependenceDisplay
        for feat in features:
            fig = plt.figure(figsize=(4.8, 4.0))
            ax = plt.gca()
            PartialDependenceDisplay.from_estimator(model, X, [feat], ax=ax, kind="average")
            plt.title(f"PDP: {feat} - {label}")
            plt.tight_layout()
            plt.savefig(os.path.join(out_dir, f"pdp_{label}_{feat.replace(' ', '_')}.png"), dpi=150)
            plt.close()
    except Exception as e:
        print(f"PDP failed for {label}: {e}")


def add_gaussian_noise(X: pd.DataFrame, features: List[str], scale: float = 0.05) -> pd.DataFrame:
    Xn = X.copy()
    for f in features:
        std = Xn[f].std()
        noise = np.random.default_rng(RANDOM_STATE).normal(0.0, scale * std, size=len(Xn))
        Xn[f] = Xn[f] + noise
    return Xn


def single_feature_ablation(X: pd.DataFrame, feature: str) -> pd.DataFrame:
    Xa = X.copy()
    Xa[feature] = X[feature].mean()
    return Xa


def crossval_threshold_on_train(model, X_train: pd.DataFrame, y_train: pd.Series, method: str = None) -> Tuple[float, object]:
    base = model
    if method in {"sigmoid", "isotonic"}:
        base = CalibratedClassifierCV(base, method=method, cv=N_INNER_FOLDS, n_jobs=1)
    oof_prob = cross_val_predict(base, X_train, y_train, cv=N_INNER_FOLDS, method="predict_proba", n_jobs=1)[:, 1]
    thr = choose_threshold_for_target_sensitivity(y_train.values, oof_prob, TARGET_SENSITIVITY)
    base.fit(X_train, y_train)
    return thr, base


def evaluate_outer_fold(model_name: str, base_model, param_grid, X_train, y_train, X_test, y_test, paths: Dict[str, str], fold_idx: int) -> List[Dict[str, object]]:
    best_model, best_params, _ = grid_search_auc(base_model, param_grid, X_train, y_train)

    results = []

    variants = [("uncal", None), ("platt", "sigmoid"), ("isotonic", "isotonic")]
    for variant_name, calib_method in variants:
        thr, fitted = crossval_threshold_on_train(best_model, X_train, y_train, method=calib_method)

        y_prob_test = fitted.predict_proba(X_test)[:, 1]

        base_metrics = compute_all_metrics(y_test.values, y_prob_test, threshold=0.5)
        high_recall_metrics = compute_all_metrics(y_test.values, y_prob_test, threshold=thr)

        label = f"{model_name}_{variant_name}_fold{fold_idx}"
        plot_roc_pr_ppv_vs_sens(y_test.values, y_prob_test, label=label, out_dir=paths["plots"])
        reliability_plot(y_test.values, y_prob_test, title=f"Reliability {label}", out_path=os.path.join(paths["plots"], f"reliability_{label}.png"))

        top3 = None
        try:
            underlying = best_model  # use tuned, fitted estimator for interpretability
            if HAVE_SHAP:
                shap_imp = get_shap_importances(underlying, X_train)
            else:
                perm = permutation_importance(underlying, X_train, y_train, n_repeats=10, random_state=RANDOM_STATE, n_jobs=1)
                shap_imp = pd.Series(perm.importances_mean, index=X_train.columns).sort_values(ascending=False)
            top3 = list(shap_imp.head(3).index)
            plt.figure(figsize=(6, 4))
            shap_imp.head(20).iloc[::-1].plot(kind="barh")
            plt.title(f"Feature importance - {label}")
            plt.tight_layout()
            plt.savefig(os.path.join(paths["plots"], f"importance_{label}.png"), dpi=150)
            plt.close()
            plot_pdp(underlying, X_train, top3, out_dir=paths["plots"], label=label)
        except Exception as e:
            print(f"Importance/PDP failed for {label}: {e}")

        try:
            top_feats = top3 if top3 else list(X_train.var().sort_values(ascending=False).head(3).index)
            X_test_noisy = add_gaussian_noise(X_test, top_feats, scale=0.05)
            y_prob_noisy = fitted.predict_proba(X_test_noisy)[:, 1]
            noisy_metrics = compute_all_metrics(y_test.values, y_prob_noisy, threshold=thr)
            drops = {}
            for f in top_feats:
                X_ablate = single_feature_ablation(X_test, f)
                y_prob_ablate = fitted.predict_proba(X_ablate)[:, 1]
                m = compute_all_metrics(y_test.values, y_prob_ablate, threshold=thr)
                drops[f] = m
        except Exception as e:
            print(f"Robustness failed for {label}: {e}")
            noisy_metrics = None
            drops = {}

        result_entry = {
            "model": model_name,
            "variant": variant_name,
            "fold": fold_idx,
            "best_params": best_params,
            "threshold_high_recall": thr,
            "baseline@0.5": base_metrics,
            "+high_recall@thr": high_recall_metrics,
            "noisy@thr": noisy_metrics,
            "ablations@thr": drops,
        }
        results.append(result_entry)

    return results


def aggregate_results(all_results: List[Dict[str, object]]) -> pd.DataFrame:
    rows = []
    for r in all_results:
        base = {
            "model": r["model"],
            "variant": r["variant"],
            "fold": r["fold"],
            "threshold": r["threshold_high_recall"],
        }
        for prefix, metrics in [("baseline", r["baseline@0.5"]), ("high_recall", r["+high_recall@thr"])]:
            for k, v in metrics.items():
                rows.append({**base, "split": prefix, k: v})
    df = pd.DataFrame(rows)
    return df


def write_summary_markdown(paths: Dict[str, str], df: pd.DataFrame, all_results: List[Dict[str, object]]):
    metrics_cols = [c for c in df.columns if c not in {"model", "variant", "fold", "split", "threshold"}]
    summary = (
        df.groupby(["model", "variant", "split"]) [metrics_cols]
          .agg(["mean", "std"]).reset_index()
    )

    lines = []
    lines.append("# WDBC High-Sensitivity Screening: Summary")
    lines.append("")
    lines.append("- Target sensitivity: ≥ 0.98 (per outer fold, chosen on training via OOF predictions)")
    lines.append("- Models: Logistic Regression, Random Forest, XGBoost")
    lines.append("- Calibration: none, Platt (sigmoid), isotonic")
    lines.append("")
    lines.append("## Aggregated Metrics (mean ± std across outer folds)")
    lines.append("")

    def fmt(m, s):
        return f"{m:.3f} ± {s:.3f}"

    for (model, variant, split), grp in summary.groupby(["model", "variant", "split"]):
        lines.append(f"### {model} / {variant} / {split}")
        for metric in ["AUC", "AUCPR", "sensitivity", "specificity", "ppv", "Brier", "ECE", "accuracy", "F1"]:
            if (metric, "mean") in grp.columns:
                m = grp[(metric, "mean")].values[0]
                s = grp[(metric, "std")].values[0]
                lines.append(f"- {metric}: {fmt(m, s)}")
        lines.append("")

    lines.append("## Price of 98% Sensitivity")
    lines.append("We quantify changes from the default 0.5 threshold (baseline) to the tuned high-recall threshold:")
    lines.append("")
    for (model, variant), grp in df.groupby(["model", "variant"]):
        if set(grp["split"]) >= {"baseline", "high_recall"}:
            base = grp[grp["split"] == "baseline"]["ppv"].mean()
            high = grp[grp["split"] == "high_recall"]["ppv"].mean()
            spec_base = grp[grp["split"] == "baseline"]["specificity"].mean()
            spec_high = grp[grp["split"] == "high_recall"]["specificity"].mean()
            lines.append(f"- {model}/{variant}: PPV {base:.3f} → {high:.3f}; Specificity {spec_base:.3f} → {spec_high:.3f}")
    lines.append("")

    lines.append("## Robustness Highlights")
    for r in all_results:
        if r["noisy@thr"] is not None:
            base_ppv = r["+high_recall@thr"]["ppv"]
            base_sens = r["+high_recall@thr"]["sensitivity"]
            n_ppv = r["noisy@thr"]["ppv"]
            n_sens = r["noisy@thr"]["sensitivity"]
            lines.append(f"- {r['model']}/{r['variant']}/fold{r['fold']}: Sens {base_sens:.3f} → {n_sens:.3f}, PPV {base_ppv:.3f} → {n_ppv:.3f} under noise")

    with open(os.path.join(paths["reports"], "summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def main():
    np.random.seed(RANDOM_STATE)
    warnings.filterwarnings("ignore")

    paths = ensure_output_dirs()
    X, y = load_wdbc()

    models = build_models()
    grids = build_param_grids()

    outer_cv = StratifiedKFold(n_splits=N_OUTER_FOLDS, shuffle=True, random_state=RANDOM_STATE)

    all_results = []
    fold_idx = 0
    for train_idx, test_idx in outer_cv.split(X, y):
        fold_idx += 1
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

        for model_name, model in models.items():
            print(f"[Fold {fold_idx}] Tuning {model_name}...")
            fold_results = evaluate_outer_fold(
                model_name,
                model,
                grids[model_name],
                X_train,
                y_train,
                X_test,
                y_test,
                paths,
                fold_idx,
            )
            all_results.extend(fold_results)

    with open(os.path.join(paths["metrics"], "results_raw.json"), "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2)

    df = aggregate_results(all_results)
    df.to_csv(os.path.join(paths["metrics"], "metrics_aggregated.csv"), index=False)

    write_summary_markdown(paths, df, all_results)

    print("Done. See outputs in:")
    print(f"- Plots: {paths['plots']}")
    print(f"- Metrics: {paths['metrics']}")
    print(f"- Report: {os.path.join(paths['reports'], 'summary.md')}")


if __name__ == "__main__":
    main()

