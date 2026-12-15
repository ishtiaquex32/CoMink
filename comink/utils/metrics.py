import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def find_balanced_threshold(y_true, y_prob, min_sens=0.75, min_spec=0.75, grid=None):
    if grid is None:
        grid = np.linspace(0.05, 0.95, 901)
    rows = []
    for t in grid:
        pred = (y_prob >= t).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
        sens = tp / (tp + fn) if (tp + fn) else 0.0
        spec = tn / (tn + fp) if (tn + fp) else 0.0
        acc = (tp + tn) / len(y_true)
        rows.append((float(t), float(acc), float(sens), float(spec), float((sens + spec) / 2.0)))

    valid = [r for r in rows if r[2] >= min_sens and r[3] >= min_spec]
    if valid:
        best = max(valid, key=lambda r: (r[4], r[1], -abs(r[2] - r[3])))
    else:
        best = min(
            rows,
            key=lambda r: (max(0.0, min_sens - r[2]) + max(0.0, min_spec - r[3]), -r[4], -r[1]),
        )
    return {
        "threshold": best[0],
        "accuracy": best[1],
        "sensitivity": best[2],
        "specificity": best[3],
        "balanced_accuracy": best[4],
    }


def compute_metrics(y_true, y_prob, threshold):
    pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    sens = tp / (tp + fn) if (tp + fn) else 0.0
    spec = tn / (tn + fp) if (tn + fp) else 0.0
    return {
        "auc": float(roc_auc_score(y_true, y_prob)),
        "accuracy": float(accuracy_score(y_true, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, pred)),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "sensitivity": float(sens),
        "specificity": float(spec),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "threshold": float(threshold),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def choose_fusion_alpha(y_val, prob_feat, prob_dl, alphas=None):
    if alphas is None:
        alphas = np.linspace(0.0, 1.0, 101)
    scores = [float(roc_auc_score(y_val, a * prob_feat + (1.0 - a) * prob_dl)) for a in alphas]
    best_auc = max(scores)
    tied = [a for a, s in zip(alphas, scores) if np.isclose(s, best_auc, atol=1e-12, rtol=0.0)]
    best_alpha = min(tied, key=lambda a: (abs(a - 0.5), a))
    return float(best_alpha), float(best_auc)


def aggregate_seed_metrics(per_seed):
    keys = ("auc", "accuracy", "f1", "sensitivity", "specificity", "balanced_accuracy")
    summary = {}
    for k in keys:
        vals = np.array([m[k] * 100.0 for m in per_seed], dtype=np.float64)
        summary[k] = {"mean": float(vals.mean()), "std": float(vals.std(ddof=1) if len(vals) > 1 else 0.0)}
    return summary
