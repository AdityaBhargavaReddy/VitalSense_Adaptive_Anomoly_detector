import numpy as np
from sklearn.metrics import precision_recall_fscore_support, roc_auc_score

def compute_window_labels(length, window_size, anomalies):
    labels = np.zeros(length - window_size + 1, dtype=int)
    for a, pos in anomalies:
        if a == 'spike':
            labels[max(0,pos-window_size//2):pos+window_size//2] = 1
        if a == 'drift':
            labels[pos:] = 1
        if a == 'arrhythmia':
            labels[pos:pos+50] = 1
    return labels

def threshold_and_metrics(scores, labels, k=3):
    thr = np.mean(scores) + k*np.std(scores)
    preds = (np.array(scores) > thr).astype(int)
    p, r, f, _ = precision_recall_fscore_support(labels, preds, average='binary', zero_division=0)
    try:
        roc = roc_auc_score(labels, scores) if len(np.unique(labels))>1 else float('nan')
    except Exception:
        roc = float('nan')
    return dict(precision=p, recall=r, f1=f, roc=roc, thr=thr)
