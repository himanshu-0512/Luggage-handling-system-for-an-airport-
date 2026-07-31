"""
evaluate.py
-----------
Evaluation metrics and diagnostic plots for the jam-prediction models.

Because jams are rare (~0.6% of bags), plain accuracy is misleading
(predicting "no jam" always would give >99% accuracy). We therefore
report precision, recall, F1, ROC-AUC and PR-AUC (precision-recall AUC),
which is the more informative metric for highly imbalanced problems.
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
    average_precision_score,
    precision_recall_curve,
)


def evaluate_model(name, pipe, X_test, y_test, output_dir):
    y_pred = pipe.predict(X_test)
    y_proba = pipe.predict_proba(X_test)[:, 1]

    report = classification_report(y_test, y_pred, digits=3, zero_division=0)
    roc_auc = roc_auc_score(y_test, y_proba)
    pr_auc = average_precision_score(y_test, y_proba)
    cm = confusion_matrix(y_test, y_pred)

    summary = (
        f"===== {name} =====\n"
        f"ROC-AUC: {roc_auc:.4f}\n"
        f"PR-AUC (average precision): {pr_auc:.4f}\n\n"
        f"Confusion matrix (rows=actual, cols=predicted):\n{cm}\n\n"
        f"Classification report:\n{report}\n"
    )
    print(summary)

    with open(f"{output_dir}/metrics_{name}.txt", "w") as f:
        f.write(summary)

    _plot_confusion_matrix(cm, name, output_dir)
    _plot_roc_curve(y_test, y_proba, name, output_dir, roc_auc)
    _plot_pr_curve(y_test, y_proba, name, output_dir, pr_auc)

    return {"roc_auc": roc_auc, "pr_auc": pr_auc, "confusion_matrix": cm}


def _plot_confusion_matrix(cm, name, output_dir):
    fig, ax = plt.subplots(figsize=(4, 4))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_title(f"Confusion Matrix - {name}")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["No Jam", "Jam"])
    ax.set_yticklabels(["No Jam", "Jam"])
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, cm[i, j], ha="center", va="center", color="black")
    fig.colorbar(im)
    fig.tight_layout()
    fig.savefig(f"{output_dir}/figures/confusion_matrix_{name}.png", dpi=150)
    plt.close(fig)


def _plot_roc_curve(y_test, y_proba, name, output_dir, roc_auc):
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(fpr, tpr, label=f"AUC = {roc_auc:.3f}")
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(f"ROC Curve - {name}")
    ax.legend()
    fig.tight_layout()
    fig.savefig(f"{output_dir}/figures/roc_curve_{name}.png", dpi=150)
    plt.close(fig)


def _plot_pr_curve(y_test, y_proba, name, output_dir, pr_auc):
    precision, recall, _ = precision_recall_curve(y_test, y_proba)
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(recall, precision, label=f"AP = {pr_auc:.3f}")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title(f"Precision-Recall Curve - {name}")
    ax.legend()
    fig.tight_layout()
    fig.savefig(f"{output_dir}/figures/pr_curve_{name}.png", dpi=150)
    plt.close(fig)


def plot_feature_importance(pipe, output_dir, top_n=15):
    """Plot Random Forest feature importances (only valid for tree models)."""
    model = pipe.named_steps["model"]
    if not hasattr(model, "feature_importances_"):
        return

    preprocessor = pipe.named_steps["preprocess"]
    feature_names = preprocessor.get_feature_names_out()
    importances = model.feature_importances_

    order = np.argsort(importances)[::-1][:top_n]
    top_features = feature_names[order]
    top_importances = importances[order]

    fig, ax = plt.subplots(figsize=(7, 6))
    ax.barh(range(len(top_features)), top_importances[::-1])
    ax.set_yticks(range(len(top_features)))
    ax.set_yticklabels([f.split("__")[-1] for f in top_features[::-1]])
    ax.set_xlabel("Importance")
    ax.set_title("Top Feature Importances (Random Forest)")
    fig.tight_layout()
    fig.savefig(f"{output_dir}/figures/feature_importance.png", dpi=150)
    plt.close(fig)
