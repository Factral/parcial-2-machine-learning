from __future__ import annotations

import os
from typing import Dict, Tuple

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn import metrics
from sklearn.calibration import CalibrationDisplay


def compute_threshold_by_youden(y_true: np.ndarray, y_proba: np.ndarray) -> float:

    fpr, tpr, thresholds = metrics.roc_curve(y_true, y_proba)
    youden = tpr - fpr
    idx = int(np.argmax(youden))
    return float(thresholds[idx])


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_proba: np.ndarray) -> Dict[str, float]:

    acc = metrics.accuracy_score(y_true, y_pred)
    bal_acc = metrics.balanced_accuracy_score(y_true, y_pred)
    f1 = metrics.f1_score(y_true, y_pred)
    roc = metrics.roc_auc_score(y_true, y_proba)
    brier = metrics.brier_score_loss(y_true, y_proba)
    return {
        "accuracy": float(acc),
        "balanced_accuracy": float(bal_acc),
        "f1": float(f1),
        "roc_auc": float(roc),
        "brier": float(brier),
    }


def plot_roc(y_true: np.ndarray, y_proba: np.ndarray, title: str, out_path: str) -> None:

    fpr, tpr, _ = metrics.roc_curve(y_true, y_proba)
    auc = metrics.roc_auc_score(y_true, y_proba)
    plt.figure(figsize=(5, 5))
    plt.plot(fpr, tpr, label=f"ROC AUC = {auc:.3f}")
    plt.plot([0, 1], [0, 1], "k--")
    plt.xlabel("FPR")
    plt.ylabel("TPR")
    plt.title(title)
    plt.legend(loc="lower right")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def plot_confusion(y_true: np.ndarray, y_pred: np.ndarray, title: str, out_path: str, labels: Tuple[str, str] = ("ok", "defect")) -> None:

    cm = metrics.confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(4.5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels)
    plt.ylabel("True")
    plt.xlabel("Pred")
    plt.title(title)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def plot_calibration(y_true: np.ndarray, y_proba: np.ndarray, title: str, out_path: str) -> None:

    fig, ax = plt.subplots(figsize=(5, 5))
    CalibrationDisplay.from_predictions(y_true, y_proba, n_bins=10, strategy="quantile", ax=ax)
    ax.set_title(title)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


