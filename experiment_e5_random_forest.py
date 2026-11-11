"""Evaluate Random Forests on the existing cached E5 vectors and grouped splits.

Run from the project folder: python experiment_e5_random_forest.py
Model and probability-offset selection uses development folds only. This script
does not modify the application's classifier, embeddings, or split files.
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

OUT = Path(__file__).resolve().parent / 'outputs' / 'e5-random-forest-20261110'
LABELS = train.LABELS
SEED = 42


def build_forest(cfg, y):
    classes = np.unique(y)
    weights = compute_class_weight('balanced', classes=classes, y=y)
    factors = dict(zip(LABELS, cfg['class_factors']))
    return RandomForestClassifier(
        n_estimators=cfg['trees'], max_features=cfg['max_features'],
        max_depth=cfg['max_depth'], min_samples_leaf=cfg['min_samples_leaf'],
        class_weight={k: v * factors[k] for k, v in zip(classes, weights)},
        n_jobs=4, random_state=SEED,
    )


def probabilities(model, x):
    return model.predict_proba(x)[:, [list(model.classes_).index(k) for k in LABELS]]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    dev = pd.concat([train.load('train'), train.load('val')], ignore_index=True)
    x, dev_cache = e5.saved_vectors(dev.clean)
    y = dev.label.to_numpy()
    truth = np.tile(np.array([LABELS.index(v) for v in y]), 3)
    folds = []
    for repeat in range(3):
        cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED + repeat)
        folds.extend((repeat, tr, va) for tr, va in cv.split(dev, y, dev.group))

    configs = []
    for features, leaf in [('sqrt', 1), ('sqrt', 2), ('sqrt', 4),
                           (0.05, 1), (0.05, 2), (0.1, 1), (0.1, 2), (0.15, 2)]:
        configs.append({'trees': 100, 'max_features': features, 'max_depth': None,
                        'min_samples_leaf': leaf, 'class_factors': [1., 1., 1.]})
    for factors in [[1.25, 1., 1.], [0.8, 1., 1.], [1., 1.25, 1.], [1., 1., 1.25]]:
        configs.append({'trees': 100, 'max_features': 'sqrt', 'max_depth': None,
                        'min_samples_leaf': 2, 'class_factors': factors})
    for depth in [8, 16, 32]:
        configs.append({'trees': 100, 'max_features': 'sqrt', 'max_depth': depth,
                        'min_samples_leaf': 1, 'class_factors': [1., 1., 1.]})

    # A shared offset is redundant. The forest offsets apply to probabilities,
    # and therefore have a different meaning from the SVM decision offsets.
    offsets = np.array([[0., i, u] for i in np.arange(-.2, .201, .025)
                        for u in np.arange(-.2, .201, .025)])
    offsets = np.unique(np.vstack([offsets, [0., 0., 0.]]).round(6), axis=0)
    records, oof = [], []
    start = time.monotonic()
    for idx, cfg in enumerate(configs):
        scores = np.empty((3, len(dev), 3))
        for repeat, tr, va in folds:
            model = build_forest(cfg, y[tr]).fit(x[tr], y[tr])
            scores[repeat, va] = probabilities(model, x[va])
        scores = scores.reshape(-1, 3)
        oof.append(scores)
        fs = e5.offset_search(scores, truth, offsets)
        for off, f in zip(offsets, fs):
            records.append({'config_id': idx, 'inquiry_offset': off[1], 'unspecified_offset': off[2],
                            'complaint_f1': f[0], 'inquiry_f1': f[1], 'unspecified_f1': f[2],
                            'macro_f1': f.mean(), 'target_f1': f[1:].mean()})
        print(f'{idx+1}/{len(configs)} {cfg} elapsed={time.monotonic()-start:.0f}s', flush=True)

    results = pd.DataFrame(records)
    results.to_csv(OUT / 'all_trials.csv', index=False)
    plain = results[(results.inquiry_offset == 0.) & (results.unspecified_offset == 0.)]
    best_plain = plain.sort_values(['macro_f1', 'target_f1'], ascending=False).iloc[0]
    best_macro = results.sort_values(['macro_f1', 'target_f1'], ascending=False).iloc[0]

    # Reproduce the production baseline on the exact same folds and vectors.
    base_scores = np.empty((3, len(dev), 3))
    for repeat, tr, va in folds:
        base_scores[repeat, va] = e5.decisions(e5.classifier(e5.BASE, y[tr]).fit(x[tr], y[tr]), x[va])
    base_scores = base_scores.reshape(-1, 3)
    base_pred = np.asarray(LABELS)[np.argmax(base_scores + e5.BASE_OFFSETS, axis=1)]
    base_dev = e5.summary(np.tile(y, 3), base_pred)
    minimum_complaint = base_dev['per_class']['شكوى']['f1-score'] - 0.02
    eligible = results[results.complaint_f1 >= minimum_complaint]
    best_focus = (eligible if len(eligible) else results).sort_values(
        ['target_f1', 'macro_f1'], ascending=False).iloc[0]

    # The test split is opened only after all selections above are frozen.
    test = train.load('test')
    xt, test_cache = e5.saved_vectors(test.clean)
    baseline_model = e5.classifier(e5.BASE, y).fit(x, y)
    baseline_test_pred = np.asarray(LABELS)[np.argmax(e5.decisions(baseline_model, xt) + e5.BASE_OFFSETS, axis=1)]
    evaluations = {'baseline_svm': {'config': e5.BASE, 'offsets': dict(zip(LABELS, e5.BASE_OFFSETS)),
                                    'dev_repeated_oof': base_dev,
                                    'dev_each_repeat': [e5.summary(y, p) for p in np.split(base_pred, 3)],
                                    'test': e5.summary(test.label, baseline_test_pred)}}
    pd.DataFrame({'id': test.id, 'label': test.label, 'prediction': baseline_test_pred}).to_csv(
        OUT / 'baseline_svm_test_predictions.csv', index=False, encoding='utf-8-sig')
    for name, row in [('forest_plain', best_plain), ('forest_macro', best_macro), ('forest_focus', best_focus)]:
        idx = int(row.config_id)
        off = [0., float(row.inquiry_offset), float(row.unspecified_offset)]
        pred = np.asarray(LABELS)[np.argmax(oof[idx] + off, axis=1)]
        fitted = build_forest(configs[idx], y).fit(x, y)
        test_pred = np.asarray(LABELS)[np.argmax(probabilities(fitted, xt) + off, axis=1)]
        evaluations[name] = {'config': configs[idx], 'probability_offsets': dict(zip(LABELS, off)),
                             'dev_repeated_oof': e5.summary(np.tile(y, 3), pred),
                             'dev_each_repeat': [e5.summary(y, p) for p in np.split(pred, 3)],
                             'test': e5.summary(test.label, test_pred)}
        pd.DataFrame({'id': test.id, 'label': test.label, 'prediction': test_pred}).to_csv(
            OUT / f'{name}_test_predictions.csv', index=False, encoding='utf-8-sig')

    report = {'method': '5-fold stratified group CV repeated 3 times; all selections use development only',
              'selection': {'forest_plain': 'best development macro F1, offsets fixed at zero',
                            'forest_macro': 'best development macro F1 across probability offsets',
                            'forest_focus': 'best development mean inquiry/unspecified F1, with complaint F1 within 0.02 of SVM baseline when possible'},
              'focus_constraint_met': bool(len(eligible)), 'note': 'Repeated OOF predictions are correlated; the test split has been used in previous evaluations.',
              'encoder': train.MODEL_ID, 'revision': train.REVISION, 'dev_cache': str(dev_cache),
              'test_cache': str(test_cache), 'dev_count': len(dev), 'test_count': len(test),
              'forest_configs': configs, 'offset_combinations_per_config': len(offsets),
              'total_trials': len(results), 'labels_order': LABELS, 'evaluation': evaluations}
    (OUT / 'results.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    for name, result in evaluations.items():
        print(name, 'dev macro', round(result['dev_repeated_oof']['macro_f1'], 4),
              'test macro', round(result['test']['macro_f1'], 4), flush=True)


if __name__ == '__main__':
    main()
