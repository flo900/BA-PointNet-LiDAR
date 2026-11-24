"""Read-only evaluation of 53 frozen checkpoints on 20 frozen manual TEST masks."""
import argparse
import csv
import hashlib
import json
import random
import sys
import traceback
from pathlib import Path

import numpy as np

NAMES = ['water', 'tree_canopy', 'low_vegetation', 'impervious', 'buildings', 'unsealed_surface']
BINARY = np.array([0, 0, 0, 1, 1, 0], dtype=np.int64)


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def confusion(y, p, n):
    y, p = np.asarray(y).ravel(), np.asarray(p).ravel()
    require(y.shape == p.shape and ((y >= 0) & (y < n)).all()
            and ((p >= 0) & (p < n)).all(), 'Invalid metric inputs')
    return np.bincount(y * n + p, minlength=n*n).reshape(n, n)


def from_cm(cm, names, mean_ids=None):
    actual, predicted = cm.sum(1), cm.sum(0)
    tp = cm.diagonal()
    classes = {}
    for k, name in enumerate(names):
        union = int(actual[k] + predicted[k] - tp[k])
        den = int(actual[k] + predicted[k])
        classes[name] = dict(reference=int(actual[k]), predicted=int(predicted[k]), tp=int(tp[k]),
            recall=float(tp[k]/actual[k]) if actual[k] else None,
            precision=float(tp[k]/predicted[k]) if predicted[k] else None,
            iou=float(tp[k]/union) if union else None,
            f1=float(2*tp[k]/den) if den else None)
    ids = list(range(len(names))) if mean_ids is None else mean_ids
    ious = [classes[names[k]]['iou'] for k in ids if classes[names[k]]['iou'] is not None]
    return dict(n=int(cm.sum()), accuracy=float(tp.sum()/cm.sum()) if cm.sum() else None,
                mean_iou=float(np.mean(ious)) if ious else None,
                mean_iou_classes=[names[k] for k in ids if classes[names[k]]['iou'] is not None],
                confusion_matrix=cm.tolist(), classes=classes)


def evaluate(y, p, num_classes):
    keep = y >= 0
    yy, pp = y[keep].astype(np.int64), p[keep].astype(np.int64)
    full = confusion(yy, pp, 6)
    common = confusion(yy[yy < 5], pp[yy < 5], 6)
    binary = confusion(BINARY[yy], BINARY[pp], 2)
    gravel = full[5]
    return dict(binary=from_cm(binary, ['unsealed', 'sealed']),
        common_five_reference=from_cm(common, NAMES, list(range(5))),
        six_class_reference=from_cm(full, NAMES) if num_classes == 6 else None,
        diagnostic_six_by_six_confusion_matrix=full.tolist(),
        gravel=dict(n=int(gravel.sum()),
            recall=float(gravel[5]/gravel.sum()) if num_classes == 6 and gravel.sum() else None,
            prediction_counts={name: int(gravel[k]) for k, name in enumerate(NAMES)},
            dedicated_class_available=num_classes == 6))


def csv_rows(result):
    groups = [('all', result['metrics'])] + [('gebiet_'+str(t['gebiet_id']), t['metrics']) for t in result['per_tile']]
    for group, m in groups:
        six = m['six_class_reference']
        yield dict(run=result['run'], epoch=result['epoch'], features=result['features'],
            num_classes=result['num_classes'], training_labels=result['training_labels'], group=group,
            n=m['binary']['n'], binary_accuracy=m['binary']['accuracy'], binary_miou=m['binary']['mean_iou'],
            sealed_iou=m['binary']['classes']['sealed']['iou'],
            sealed_precision=m['binary']['classes']['sealed']['precision'], sealed_recall=m['binary']['classes']['sealed']['recall'],
            common5_n=m['common_five_reference']['n'], common5_accuracy=m['common_five_reference']['accuracy'],
            common5_miou=m['common_five_reference']['mean_iou'],
            six_class_accuracy=six['accuracy'] if six else None, six_class_miou=six['mean_iou'] if six else None,
            gravel_n=m['gravel']['n'], gravel_recall=m['gravel']['recall'],
            gravel_precision=six['classes']['unsealed_surface']['precision'] if six else None,
            gravel_iou=six['classes']['unsealed_surface']['iou'] if six else None)
