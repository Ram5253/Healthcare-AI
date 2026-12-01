# train.py - Model Training
#
# Trains a Random Forest classifier on the BRFSS 2015 Diabetes dataset.
# Reuses preprocessing functions — does NOT refit the preprocessor.
# All evaluation is performed on the held-out test set only.

from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from src.preprocessing import (
    FEATURE_COLUMNS,
    build_preprocessor,
    fit_transform_train,
    load_data,
    split_features_target,
    split_train_test,
    transform_test,
    validate_dataset,
)

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR  = _PROJECT_ROOT / "models"
REPORTS_DIR = _PROJECT_ROOT / "reports"

# class_weight="balanced" compensates for the 86/14 class imbalance —
# without it the model learns to predict class-0 almost always.
MODEL = RandomForestClassifier(
    n_estimators=200,
    random_state=42,
    class_weight="balanced",
    n_jobs=-1,
)


# ---------------------------------------------------------------------------
# 1. Load preprocessed data
# ---------------------------------------------------------------------------

def load_preprocessed_data():
    df = load_data()
    validate_dataset(df)

    X, y = split_features_target(df)
    X_train, X_test, y_train, y_test = split_train_test(X, y)

    preprocessor = build_preprocessor()
    X_train_proc = fit_transform_train(preprocessor, X_train)
    X_test_proc  = transform_test(preprocessor, X_test)

    return X_train_proc, X_test_proc, y_train, y_test, preprocessor


# ---------------------------------------------------------------------------
# 2. Train
# ---------------------------------------------------------------------------

def train_model(X_train: np.ndarray, y_train: pd.Series) -> RandomForestClassifier:
    print("\nTraining Random Forest ...")
    MODEL.fit(X_train, y_train)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    save_path = MODELS_DIR / "random_forest.joblib"
    joblib.dump(MODEL, save_path)
    print(f"  Saved: {save_path}")

    return MODEL


# ---------------------------------------------------------------------------
# 3. Evaluate
# ---------------------------------------------------------------------------

def evaluate_model(model: RandomForestClassifier, X_test: np.ndarray, y_test: pd.Series) -> dict:
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    metrics = {
        "accuracy":  round(accuracy_score(y_test, y_pred), 4),
        "precision": round(precision_score(y_test, y_pred, zero_division=0), 4),
        "recall":    round(recall_score(y_test, y_pred, zero_division=0), 4),
        "f1":        round(f1_score(y_test, y_pred, zero_division=0), 4),
        "roc_auc":   round(roc_auc_score(y_test, y_prob), 4),
        "_y_pred":   y_pred,
        "_y_prob":   y_prob,
    }

    print(f"\n{'='*50}")
    print("  Random Forest — Evaluation Results")
    print(f"{'='*50}")
    print(f"  Accuracy  : {metrics['accuracy']:.4f}")
    print(f"  Precision : {metrics['precision']:.4f}")
    print(f"  Recall    : {metrics['recall']:.4f}")
    print(f"  F1-score  : {metrics['f1']:.4f}")
    print(f"  ROC-AUC   : {metrics['roc_auc']:.4f}")
    print(f"\nClassification Report:\n")
    print(classification_report(y_test, y_pred, target_names=["No Diabetes", "Diabetes"]))

    return metrics


# ---------------------------------------------------------------------------
# 4. Plots
# ---------------------------------------------------------------------------

def plot_confusion_matrix(y_test, y_pred) -> None:
    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(7, 6))
    ConfusionMatrixDisplay(cm, display_labels=["No Diabetes (0)", "Diabetes (1)"]).plot(
        ax=ax, colorbar=True, cmap="Blues"
    )
    ax.set_title("Confusion Matrix — Random Forest", fontsize=13)
    plt.tight_layout()

    out_dir = REPORTS_DIR / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "confusion_matrix_random_forest.png"
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"  Saved: {out_path}")


def plot_roc_curve(y_test, y_prob, auc_score: float) -> None:
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(fpr, tpr, lw=2, label=f"Random Forest  (AUC = {auc_score:.4f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Random classifier (AUC = 0.50)")
    ax.set_xlabel("False Positive Rate", fontsize=12)
    ax.set_ylabel("True Positive Rate (Recall)", fontsize=12)
    ax.set_title("ROC Curve — Random Forest", fontsize=13)
    ax.legend(loc="lower right", fontsize=10)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()

    out_dir = REPORTS_DIR / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "roc_curve_random_forest.png"
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"  Saved: {out_path}")


def plot_feature_importance(model: RandomForestClassifier) -> None:
    importances = model.feature_importances_
    indices = np.argsort(importances)[::-1][:20]

    top_features    = [FEATURE_COLUMNS[i] for i in indices]
    top_importances = importances[indices]

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(top_features[::-1], top_importances[::-1], color="steelblue")
    ax.set_xlabel("Mean Decrease in Impurity (Feature Importance)", fontsize=11)
    ax.set_title("Random Forest — Top 20 Feature Importances", fontsize=13)
    ax.grid(axis="x", alpha=0.3)
    plt.tight_layout()

    out_dir = REPORTS_DIR / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "feature_importance_random_forest.png"
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"  Saved: {out_path}")


# ---------------------------------------------------------------------------
# 5. Full runner
# ---------------------------------------------------------------------------

def run_training() -> dict:
    print("\n" + "="*50)
    print("  Random Forest Training")
    print("="*50)

    X_train, X_test, y_train, y_test, preprocessor = load_preprocessed_data()

    model   = train_model(X_train, y_train)
    metrics = evaluate_model(model, X_test, y_test)

    plot_confusion_matrix(y_test, metrics["_y_pred"])
    plot_roc_curve(y_test, metrics["_y_prob"], metrics["roc_auc"])
    plot_feature_importance(model)

    # Save metrics summary (scalar values only).
    summary = {k: v for k, v in metrics.items() if not k.startswith("_")}
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([{"model": "random_forest", **summary}]).to_csv(
        REPORTS_DIR / "model_results.csv", index=False
    )
    print(f"\n  Results saved: {REPORTS_DIR / 'model_results.csv'}")
    print("\nTraining complete.\n")

    return {"model": model, "metrics": summary}


if __name__ == "__main__":
    run_training()
