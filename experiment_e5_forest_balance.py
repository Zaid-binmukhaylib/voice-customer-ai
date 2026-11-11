"""Explore Random Forest class balancing on the project's existing E5 cache.

Run from the project folder: python experiment_e5_forest_balance.py
Resampling is confined to each training fold. Models and offsets are selected
using development folds; the existing test split is assessed after selection.
"""
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.utils.class_weight import compute_class_weight

import experiment_e5_offsets as e5
import train

OUT = Path(__file__).resolve().parent / 'outputs' / 'e5-forest-balance-20261110'
LABELS = train.LABELS


def resample_training(x, y, strategy, seed):
    if strategy == 'none':
        return x, y
    rng = np.random.default_rng(seed)
    groups = [np.flatnonzero(y == label) for label in LABELS]
    counts = [len(g) for g in groups]
    if min(counts) == 0:
        raise ValueError('All labels must occur in each training fold')
    kind, amount = strategy.split('_')
    amount = float(amount)
    indices = []
    for group in groups:
        if kind == 'over':
            size = int(round(len(group) + amount * (max(counts) - len(group))))
            indices.extend(group)
            indices.extend(rng.choice(group, size=size - len(group), replace=True))
        elif kind == 'under':
            size = int(round(len(group) - amount * (len(group) - min(counts))))
            indices.extend(rng.choice(group, size=size, replace=False))
        else:
            raise ValueError(strategy)
    indices = np.asarray(indices, dtype=int)
    rng.shuffle(indices)
    return x[indices], y[indices]


def fit(cfg, x, y, seed):
    x, y = resample_training(x, y, cfg['sampling'], seed)
    weights = dict(zip(LABELS, cfg['factors']))
    sample_weight = np.array([weights[label] for label in y])
    class_weight = cfg['class_weight']
    if class_weight == 'balanced':
        # The installed sklearn computes preset balanced weights using
        # sample_weight, which would cancel per-class factors. Compute base
        # weights from the unweighted training labels before multiplying them.
        classes = np.unique(y)
        values = compute_class_weight('balanced', classes=classes, y=y)
        class_weight = dict(zip(classes, values))
    model = RandomForestClassifier(
        n_estimators=cfg['trees'], max_features=cfg['features'],
        min_samples_leaf=cfg['leaf'], max_depth=cfg['depth'],
        class_weight=class_weight, n_jobs=4, random_state=42,
    )
    model.fit(x, y, sample_weight=sample_weight)
    return model


def scores(model, x):
    return model.predict_proba(x)[:, [list(model.classes_).index(k) for k in LABELS]]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    dev = pd.concat([train.load('train'), train.load('val')], ignore_index=True)
    x, dev_cache = e5.saved_vectors(dev.clean)
    y = dev.label.to_numpy()
    truth = np.tile(np.array([LABELS.index(v) for v in y]), 3)
    folds = []
    for repeat in range(3):
        cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42 + repeat)
        folds.extend((repeat, fold, tr, va) for fold, (tr, va) in
                     enumerate(cv.split(dev, y, dev.group)))

    common = {'trees': 100, 'features': 'sqrt', 'leaf': 2, 'depth': None}
    configs = []
    for weight in [None, 'balanced', 'balanced_subsample']:
        for factors in [[1., 1., 1.], [1., 1.35, 1.], [1., 1., 1.35], [0.8, 1., 1.]]:
            configs.append({**common, 'class_weight': weight, 'factors': factors, 'sampling': 'none'})
    for sampling in ['over_0.5', 'over_1.0', 'under_0.5', 'under_1.0']:
        for weight in [None, 'balanced_subsample']:
            configs.append({**common, 'class_weight': weight, 'factors': [1., 1., 1.],
                            'sampling': sampling})
    for leaf, features in [(1, 'sqrt'), (4, 'sqrt'), (2, 0.1)]:
        configs.append({**common, 'leaf': leaf, 'features': features,
                        'class_weight': 'balanced_subsample', 'factors': [1., 1., 1.], 'sampling': 'none'})

    offsets = np.array([[0., i, u] for i in np.arange(-.3, .301, .025)
                        for u in np.arange(-.3, .301, .025)])
    offsets = np.unique(np.vstack([offsets, [0., 0., 0.]]).round(6), axis=0)
    all_rows, oof = [], []
    started = time.monotonic()

    def run_config(idx, cfg):
        pred_scores = np.empty((3, len(dev), 3))
        for repeat, fold, tr, va in folds:
            model = fit(cfg, x[tr], y[tr], 420 + repeat * 5 + fold)
            pred_scores[repeat, va] = scores(model, x[va])
        pred_scores = pred_scores.reshape(-1, 3)
        oof.append(pred_scores)
        fs = e5.offset_search(pred_scores, truth, offsets)
        for offset, f in zip(offsets, fs):
            all_rows.append({'config_id': idx, 'inquiry_offset': offset[1], 'unspecified_offset': offset[2],
                             'complaint_f1': f[0], 'inquiry_f1': f[1], 'unspecified_f1': f[2],
                             'macro_f1': f.mean(), 'target_f1': f[1:].mean()})
        print(f'{idx+1}: {cfg} elapsed={time.monotonic()-started:.0f}s', flush=True)

    for index, cfg in enumerate(configs):
        run_config(index, cfg)

    # Compare a larger forest for the best initial macro-F1 configuration.
    first = pd.DataFrame(all_rows)
    initial_best = first.sort_values(['macro_f1', 'target_f1'], ascending=False).iloc[0]
    configs.append({**configs[int(initial_best.config_id)], 'trees': 250})
    run_config(len(configs) - 1, configs[-1])
    results = pd.DataFrame(all_rows)
    results.to_csv(OUT / 'all_trials.csv', index=False)

    baseline_scores = np.empty((3, len(dev), 3))
    for repeat, fold, tr, va in folds:
        baseline_scores[repeat, va] = e5.decisions(e5.classifier(e5.BASE, y[tr]).fit(x[tr], y[tr]), x[va])
    baseline_pred = np.asarray(LABELS)[np.argmax(baseline_scores.reshape(-1, 3) + e5.BASE_OFFSETS, axis=1)]
    baseline_dev = e5.summary(np.tile(y, 3), baseline_pred)
    eligible = results[results.complaint_f1 >= baseline_dev['per_class']['شكوى']['f1-score'] - .02]
    macro = results.sort_values(['macro_f1', 'target_f1'], ascending=False).iloc[0]
    focus = (eligible if len(eligible) else results).sort_values(['target_f1', 'macro_f1'], ascending=False).iloc[0]
    plain = results[(results.inquiry_offset == 0) & (results.unspecified_offset == 0)].sort_values(
        ['macro_f1', 'target_f1'], ascending=False).iloc[0]

    # The test split is read only after all the selections above are frozen.
    test = train.load('test')
    xt, test_cache = e5.saved_vectors(test.clean)
    base_model = e5.classifier(e5.BASE, y).fit(x, y)
    base_test = np.asarray(LABELS)[np.argmax(e5.decisions(base_model, xt) + e5.BASE_OFFSETS, axis=1)]
    evaluation = {'baseline_svm': {'config': e5.BASE, 'offsets': dict(zip(LABELS, e5.BASE_OFFSETS)),
                                   'dev_repeated_oof': baseline_dev,
                                   'dev_each_repeat': [e5.summary(y, p) for p in np.split(baseline_pred, 3)],
                                   'test': e5.summary(test.label, base_test)}}
    pd.DataFrame({'id': test.id, 'label': test.label, 'prediction': base_test}).to_csv(
        OUT / 'baseline_svm_test_predictions.csv', index=False, encoding='utf-8-sig')
    for name, row in [('forest_plain', plain), ('forest_macro', macro), ('forest_focus', focus)]:
        idx = int(row.config_id)
        off = [0., float(row.inquiry_offset), float(row.unspecified_offset)]
        dev_pred = np.asarray(LABELS)[np.argmax(oof[idx] + off, axis=1)]
        model = fit(configs[idx], x, y, 420)
        test_pred = np.asarray(LABELS)[np.argmax(scores(model, xt) + off, axis=1)]
        evaluation[name] = {'config': configs[idx], 'probability_offsets': dict(zip(LABELS, off)),
                            'dev_repeated_oof': e5.summary(np.tile(y, 3), dev_pred),
                            'dev_each_repeat': [e5.summary(y, p) for p in np.split(dev_pred, 3)],
                            'test': e5.summary(test.label, test_pred)}
        pd.DataFrame({'id': test.id, 'label': test.label, 'prediction': test_pred}).to_csv(
            OUT / f'{name}_test_predictions.csv', index=False, encoding='utf-8-sig')

    output = {'method': 'stratified grouped 5-fold CV repeated 3 times; resampling only within each training fold',
              'selection': {'forest_plain': 'highest development macro F1 without offsets',
                            'forest_macro': 'highest development macro F1 with offsets',
                            'forest_focus': 'highest mean F1 for inquiry and unspecified with complaint F1 at most 0.02 below SVM when possible'},
              'focus_constraint_met': bool(len(eligible)),
              'note': 'Repeated predictions are correlated, the test set was previously evaluated, and random oversampling creates exact copies in training only.',
              'encoder': train.MODEL_ID, 'revision': train.REVISION, 'dev_cache': str(dev_cache),
              'test_cache': str(test_cache), 'dev_count': len(dev), 'test_count': len(test),
              'dev_class_counts': dev.label.value_counts().to_dict(), 'configs': configs,
              'offset_combinations_per_config': len(offsets), 'total_trials': len(results),
              'labels_order': LABELS, 'evaluation': evaluation}
    (OUT / 'results.json').write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding='utf-8')
    for name, result in evaluation.items():
        print(name, 'dev macro', round(result['dev_repeated_oof']['macro_f1'], 4),
              'test macro', round(result['test']['macro_f1'], 4), flush=True)


if __name__ == '__main__':
    main()
