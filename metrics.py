from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)


def classification_metrics(targets, predictions, num_classes):
    labels = list(range(int(num_classes)))
    precision, recall, per_f1, support = precision_recall_fscore_support(
        targets, predictions, labels=labels, zero_division=0
    )
    matrix = confusion_matrix(targets, predictions, labels=labels)
    return {
        "accuracy": float(accuracy_score(targets, predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(targets, predictions)),
        "macro_f1": float(f1_score(targets, predictions, labels=labels, average="macro", zero_division=0)),
        "micro_f1": float(f1_score(targets, predictions, average="micro", zero_division=0)),
        "weighted_f1": float(f1_score(targets, predictions, average="weighted", zero_division=0)),
        "worst_class_recall": float(np.min(recall)),
        "per_class_precision": precision.tolist(),
        "per_class_recall": recall.tolist(),
        "per_class_f1": per_f1.tolist(),
        "per_class_support": support.astype(int).tolist(),
        "confusion_matrix": matrix.astype(int).tolist(),
    }


def detection_metrics(predicted_malicious, true_malicious, selected):
    selected = set(selected)
    predicted = set(predicted_malicious) & selected
    actual = set(true_malicious) & selected
    tp = len(predicted & actual)
    fp = len(predicted - actual)
    fn = len(actual - predicted)
    tn = len(selected - predicted - actual)
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "dacc": (tp + tn) / max(len(selected), 1),
        "fpr": fp / max(fp + tn, 1),
        "fnr": fn / max(fn + tp, 1),
        "detection_precision": precision,
        "detection_recall": recall,
        "detection_f1": 2 * precision * recall / max(precision + recall, 1e-12),
    }
