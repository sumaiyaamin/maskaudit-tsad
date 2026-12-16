import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def pr_auc(labels, scores):
    return float(average_precision_score(labels, scores))


def roc_auc(labels, scores):
    return float(roc_auc_score(labels, scores))


def prevalence(labels):
    return float(np.mean(labels))


def false_alarms_per_1k(labels, scores, thr):
    normal = np.asarray(labels) == 0
    return float(1000.0 * (np.asarray(scores)[normal] > thr).mean())


def events(labels):
    lab = np.asarray(labels).astype(int)
    d = np.diff(np.r_[0, lab, 0])
    return list(zip(np.where(d == 1)[0], np.where(d == -1)[0]))  # [start, end)


def event_recall_and_delay(labels, scores, thr):
    ev = events(labels)
    if not ev:
        return float("nan"), float("nan")
    hit, delays = 0, []
    for s, e in ev:
        idx = np.where(np.asarray(scores)[s:e] > thr)[0]
        if len(idx):
            hit += 1
            delays.append(int(idx[0]))
    return hit / len(ev), (float(np.mean(delays)) if delays else float("nan"))


def point_adjust(labels, pred):
    """Reported ONLY as a flagged side column to show inflation; never the headline metric."""
    pred = np.asarray(pred).astype(bool).copy()
    for s, e in events(labels):
        if pred[s:e].any():
            pred[s:e] = True
    return pred


def prf1(labels, pred):
    labels = np.asarray(labels).astype(bool)
    pred = np.asarray(pred).astype(bool)
    tp = (labels & pred).sum(); fp = (~labels & pred).sum(); fn = (labels & ~pred).sum()
    p = tp / max(tp + fp, 1); r = tp / max(tp + fn, 1)
    return float(p), float(r), float(2 * p * r / max(p + r, 1e-12))
