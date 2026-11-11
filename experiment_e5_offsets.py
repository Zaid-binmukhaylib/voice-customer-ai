"""Tune classifiers and decision offsets using the project's saved E5 vectors.

Run from the project folder: python experiment_e5_offsets.py
The grouped development folds alone select the winner; the existing test split
is evaluated only after selection. No production model or data is modified.
"""
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.svm import LinearSVC, SVC
from sklearn.utils.class_weight import compute_class_weight

import train

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'outputs' / 'e5-offset-experiments-20261110'
LABELS = train.LABELS
BASE = {'model': 'linear_svm', 'C': 0.6, 'factors': [1.25, 1., 1.]}
BASE_OFFSETS = [0., -0.02, -0.23]


def saved_vectors(texts):
    key = json.dumps([1, train.MODEL_ID, train.REVISION, list(texts)], ensure_ascii=False)
    path = train.EMBEDDINGS_DIR / (hashlib.sha256(key.encode('utf-8')).hexdigest() + '.npy')
    if not path.is_file():
        raise FileNotFoundError(f'Exact cached embedding file not found: {path}')
    x = np.load(path, allow_pickle=False)
    if x.shape != (len(texts), train.EMBEDDING_DIM) or x.dtype != np.float32 or not np.isfinite(x).all():
        raise ValueError(f'Invalid cached embeddings: {path}')
    return x, path


def classifier(cfg, y):
    classes = np.unique(y)
    balanced = compute_class_weight('balanced', classes=classes, y=y)
    factors = dict(zip(LABELS, cfg['factors']))
    weights = {c: w * factors[c] for c, w in zip(classes, balanced)}
    if cfg['model'] == 'linear_svm':
        return LinearSVC(C=cfg['C'], class_weight=weights, max_iter=5000, random_state=42)
    if cfg['model'] == 'logistic':
        return LogisticRegression(C=cfg['C'], class_weight=weights, max_iter=2000, random_state=42)
    if cfg['model'] == 'rbf_svm':
        # OVR decision scores are needed for comparable per-class offsets.
        return SVC(C=cfg['C'], gamma=cfg['gamma'], class_weight=weights,
                   decision_function_shape='ovr', break_ties=True)
    raise ValueError(cfg['model'])


def decisions(model, x):
    scores = model.decision_function(x)
    return scores[:, [list(model.classes_).index(label) for label in LABELS]]


def summary(y, pred):
    report = classification_report(y, pred, labels=LABELS, output_dict=True, zero_division=0)
    return {'accuracy': accuracy_score(y, pred), 'macro_f1': report['macro avg']['f1-score'],
            'per_class': {k: report[k] for k in LABELS},
            'confusion_matrix': confusion_matrix(y, pred, labels=LABELS).tolist()}


def offset_search(scores, truth, offsets):
    # Process all offsets together; each configuration has out-of-fold scores only.
    pred = np.argmax(scores[:, None, :] + offsets[None, :, :], axis=2)
    f = []
    for k in range(3):
        tp = ((pred == k) & (truth[:, None] == k)).sum(axis=0)
        predicted = (pred == k).sum(axis=0)
        actual = (truth == k).sum()
        f.append(np.divide(2 * tp, predicted + actual, out=np.zeros_like(tp, dtype=float),
                           where=(predicted + actual) != 0))
    return np.asarray(f).T


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    dev = pd.concat([train.load('train'), train.load('val')], ignore_index=True)
    x, dev_cache = saved_vectors(dev['clean'])
    y = dev['label'].to_numpy()
    truth = np.tile(np.array([LABELS.index(v) for v in y]), 3)
    folds = []
    for repeat in range(3):
        cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42 + repeat)
        folds.extend((repeat, tr, va) for tr, va in cv.split(dev, y, dev['group']))

    configs = [BASE]
    for c in [0.03, 0.1, 0.3, 1., 3., 10.]:
        for complaint in [0.8, 1., 1.25, 1.5]:
            configs.append({'model': 'linear_svm', 'C': c, 'factors': [complaint, 1., 1.]})
    for c in [0.1, 1., 10., 100.]:
        for complaint in [1., 1.25]:
            configs.append({'model': 'logistic', 'C': c, 'factors': [complaint, 1., 1.]})
    for c in [0.3, 1., 3., 10.]:
        for gamma in [0.1, 1., 3.]:
            configs.append({'model': 'rbf_svm', 'C': c, 'gamma': gamma, 'factors': [1.25, 1., 1.]})

    # One offset is fixed at zero because a common shift cannot change argmax.
    # RBF SVC OVR scores have a different scale, so are explored separately.
    grid = np.array([[0., i, u] for i in np.arange(-0.30, 0.301, 0.025)
                     for u in np.arange(-0.50, 0.151, 0.025)])
    grid = np.unique(np.vstack([grid, BASE_OFFSETS]), axis=0)
    all_rows, oof_scores = [], []
    started = time.monotonic()
    for idx, cfg in enumerate(configs):
        scores = np.empty((3, len(dev), 3))
        for repeat, tr, va in folds:
            model = classifier(cfg, y[tr]).fit(x[tr], y[tr])
            scores[repeat, va] = decisions(model, x[va])
        scores = scores.reshape(-1, 3)
        oof_scores.append(scores)
        fs = offset_search(scores, truth, grid)
        for offset, f in zip(grid, fs):
            all_rows.append({'config_id': idx, 'model': cfg['model'], 'C': cfg['C'],
                             'gamma': cfg.get('gamma'), 'complaint_factor': cfg['factors'][0],
                             'inquiry_offset': round(float(offset[1]), 5),
                             'unspecified_offset': round(float(offset[2]), 5),
                             'complaint_f1': f[0], 'inquiry_f1': f[1], 'unspecified_f1': f[2],
                             'macro_f1': f.mean(), 'target_f1': f[1:].mean()})
        print(f'{idx + 1}/{len(configs)} {cfg} elapsed={time.monotonic()-started:.0f}s', flush=True)

    results = pd.DataFrame(all_rows)
    baseline = results[(results.config_id == 0) & np.isclose(results.inquiry_offset, -0.02)
                       & np.isclose(results.unspecified_offset, -0.23)].iloc[0]
    # Optimize the two requested classes while retaining the overall macro F1 and
    # allowing at most a 2-point complaint F1 reduction on development folds.
    eligible = results[(results.macro_f1 >= baseline.macro_f1)
                       & (results.complaint_f1 >= baseline.complaint_f1 - 0.02)]
    ranked = eligible.sort_values(['target_f1', 'macro_f1', 'complaint_f1'], ascending=False)
    winner = ranked.iloc[0]
    # Expand the baseline classifier's offset grid in case a coarse-grid winner
    # is at an edge. This additional search is also development-only.
    wide_grid = np.array([[0., i, u] for i in np.arange(-0.40, 0.601, 0.025)
                          for u in np.arange(-0.60, 0.401, 0.025)])
    wide_grid = np.vstack([wide_grid, BASE_OFFSETS])
    wide_f = offset_search(oof_scores[0], truth, wide_grid)
    wide = pd.DataFrame({'inquiry_offset': wide_grid[:, 1], 'unspecified_offset': wide_grid[:, 2],
                         'complaint_f1': wide_f[:, 0], 'inquiry_f1': wide_f[:, 1],
                         'unspecified_f1': wide_f[:, 2], 'macro_f1': wide_f.mean(axis=1),
                         'target_f1': wide_f[:, 1:].mean(axis=1)})
    wide.to_csv(OUT / 'offset_only_wide_trials.csv', index=False)
    offset_winner = wide[(wide.macro_f1 >= baseline.macro_f1)
                         & (wide.complaint_f1 >= baseline.complaint_f1 - 0.02)].sort_values(
                             ['target_f1', 'macro_f1', 'complaint_f1'], ascending=False).iloc[0]
    # Let the expanded baseline candidate participate in selection too.
    if (offset_winner.target_f1, offset_winner.macro_f1, offset_winner.complaint_f1) > (
            winner.target_f1, winner.macro_f1, winner.complaint_f1):
        winner = offset_winner.copy()
        winner['config_id'] = 0
    results.sort_values('target_f1', ascending=False).to_csv(OUT / 'all_trials.csv', index=False)
    ranked.head(30).to_csv(OUT / 'top_eligible.csv', index=False)

    # Independent test is loaded only after all model/offset selection is finished.
    test = train.load('test')
    xt, test_cache = saved_vectors(test['clean'])
    selected = int(winner.config_id)
    evaluation = {}
    for name, index, off in [('baseline', 0, BASE_OFFSETS),
                             ('offset_only', 0, [0., offset_winner.inquiry_offset, offset_winner.unspecified_offset]),
                             ('selected', selected, [0., winner.inquiry_offset, winner.unspecified_offset])]:
        cfg = configs[index]
        dev_pred = np.asarray(LABELS)[np.argmax(oof_scores[index] + np.array(off), axis=1)]
        model = classifier(cfg, y).fit(x, y)
        test_pred = np.asarray(LABELS)[np.argmax(decisions(model, xt) + np.array(off), axis=1)]
        evaluation[name] = {'config': cfg, 'offsets': dict(zip(LABELS, map(float, off))),
                            'dev_repeated_oof': summary(np.tile(y, 3), dev_pred),
                            'dev_each_repeat': [summary(y, p) for p in np.split(dev_pred, 3)],
                            'test': summary(test['label'], test_pred)}
        pd.DataFrame({'id': test['id'], 'label': test['label'], 'prediction': test_pred}).to_csv(
            OUT / f'{name}_test_predictions.csv', index=False, encoding='utf-8-sig')
    data = {'method': '5-fold grouped CV, repeated 3 times; select using development only',
            'selection': 'maximize mean inquiry/unspecified F1; macro F1 >= baseline and complaint F1 >= baseline - 0.02',
            'note': 'Repeated OOF predictions are correlated; test was used in prior project evaluations.',
            'encoder': train.MODEL_ID, 'revision': train.REVISION, 'dev_cache': str(dev_cache),
            'test_cache': str(test_cache), 'dev_count': len(dev), 'test_count': len(test),
            'model_configs': len(configs), 'offset_combinations_per_model': len(grid),
            'total_trials': len(results) + len(wide), 'wide_offset_only_trials': len(wide),
            'labels_order': LABELS, 'evaluation': evaluation}
    (OUT / 'results.json').write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(data, ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    main()
