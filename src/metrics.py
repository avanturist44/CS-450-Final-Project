import numpy as np
from sklearn.metrics import f1_score, recall_score, roc_auc_score


def pick_thresholds(labels, probs):
    grid = np.arange(0.05, 0.96, 0.01)
    best = []
    for k in range(labels.shape[1]):
        scores = [f1_score(labels[:, k], probs[:, k] >= t, zero_division=0) for t in grid]
        best.append(float(grid[int(np.argmax(scores))]))
    return best


def compute_metrics(labels, probs, thresholds, classes):
    preds = probs >= np.asarray(thresholds)
    out = {
        "macro_f1": f1_score(labels, preds, average="macro", zero_division=0),
        "macro_auroc": roc_auc_score(labels, probs, average="macro"),
    }
    recall = recall_score(labels, preds, average=None, zero_division=0)
    for name, value in zip(classes, recall):
        out[f"recall_{name}"] = value
    return out
