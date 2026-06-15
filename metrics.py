import numpy as np
from sklearn.metrics import confusion_matrix, accuracy_score, f1_score


def confusion_components(cm):
    total = cm.sum()
    tp = np.diag(cm).astype(float)
    fp = cm.sum(axis=0) - tp
    fn = cm.sum(axis=1) - tp
    tn = total - tp - fp - fn
    return tp, fp, fn, tn


def sensitivity_per_class(tp, fn):
    denom = tp + fn
    return np.divide(tp, denom, out=np.zeros_like(tp), where=denom != 0)


def specificity_per_class(tn, fp):
    denom = tn + fp
    return np.divide(tn, denom, out=np.zeros_like(tn), where=denom != 0)


def f1_per_class(tp, fp, fn):
    precision_denom = tp + fp
    recall_denom = tp + fn
    precision = np.divide(tp, precision_denom, out=np.zeros_like(tp), where=precision_denom != 0)
    recall = np.divide(tp, recall_denom, out=np.zeros_like(tp), where=recall_denom != 0)
    f_denom = precision + recall
    return np.divide(2 * precision * recall, f_denom, out=np.zeros_like(tp), where=f_denom != 0)


def compute_metrics(y_true, y_pred):
    labels = sorted(np.unique(np.concatenate([y_true, y_pred])))
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    tp, fp, fn, tn = confusion_components(cm)

    sensitivity = sensitivity_per_class(tp, fn)
    specificity = specificity_per_class(tn, fp)
    f1 = f1_per_class(tp, fp, fn)

    return {
        "labels": labels,
        "confusion_matrix": cm,
        "global_accuracy": accuracy_score(y_true, y_pred),
        "sensitivity_per_class": dict(zip(labels, sensitivity)),
        "specificity_per_class": dict(zip(labels, specificity)),
        "f1_per_class": dict(zip(labels, f1)),
        "sensitivity_macro": sensitivity.mean(),
        "specificity_macro": specificity.mean(),
        "f1_macro": f1_score(y_true, y_pred, average="macro"),
        "f1_weighted": f1_score(y_true, y_pred, average="weighted"),
    }
