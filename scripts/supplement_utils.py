"""Shared data loading and scoring for the supplementary experiments."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import auc, average_precision_score, precision_recall_curve, roc_auc_score


ROOT = Path(__file__).resolve().parents[1]
SEEDS = (1, 7, 11, 17, 21, 33, 42, 77, 1001, 2024)
KEYS = ['firm_id', 'feature_quarter', 'target_quarter']
SPLITS = ['Train', 'Valid', 'Test']
COUNTS = ['TP', 'FP', 'TN', 'FN']
METRICS = ['precision', 'recall', 'f1', 'accuracy', 'roc_auc', 'pr_auc', 'g_mean', 'average_precision']


def read(path):
    return pd.read_csv(path, dtype={'firm_id': str, 'firm_a': str, 'firm_b': str}, float_precision='round_trip')


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def scored(y, probabilities, threshold):
    truth = np.asarray(y, dtype=bool)
    p = np.asarray(probabilities, dtype=np.float64)
    assert len(truth) == len(p) and np.isfinite(p).all()
    assert ((0. <= p) & (p <= 1.)).all()
    decisions = p >= threshold
    tp, fp, tn, fn = map(int, [(truth & decisions).sum(), (~truth & decisions).sum(),
                              (~truth & ~decisions).sum(), (truth & ~decisions).sum()])
    recall = tp/(tp+fn)
    pr, rc, _ = precision_recall_curve(truth, p)
    return {'precision': tp/(tp+fp) if tp+fp else 0., 'recall': recall, 'f1': 2*tp/(2*tp+fp+fn),
            'accuracy': (tp+tn)/len(truth), 'roc_auc': float(roc_auc_score(truth, p)),
            'pr_auc': float(auc(rc, pr)), 'g_mean': float(np.sqrt(recall * (tn/(tn+fp)))),
            'average_precision': float(average_precision_score(truth, p)), **dict(zip(COUNTS, (tp, fp, tn, fn)))}


def prediction_frame(keys, y, probabilities, threshold):
    p = np.asarray(probabilities, dtype=np.float64)
    return keys[KEYS].assign(y_true=np.asarray(y, dtype=int), probability=p,
                             prediction=(p >= threshold).astype(int), threshold=threshold)
