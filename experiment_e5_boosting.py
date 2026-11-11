"""Compare CatBoost and XGBoost on the existing cached E5 vectors.

Install experiment dependencies in the project environment: pip install
catboost xgboost. Run: python experiment_e5_boosting.py
Screen configurations on five grouped development folds, then check finalists
on three repeats. Select without using the test split; never change the app.
"""
import json
import time
from pathlib import Path

import catboost
import numpy as np
import pandas as pd
import xgboost
from catboost import CatBoostClassifier
from sklearn.model_selection import StratifiedGroupKFold
from xgboost import XGBClassifier

import experiment_e5_offsets as e5
import train

OUT = Path(__file__).resolve().parent / 'outputs' / 'e5-boosting-20261110'
LABELS = train.LABELS


def fit(cfg, x, y):
    # Multiclass balancing: sample weights estimated only on this training fold.
    counts = np.bincount(y, minlength=3)
    if (counts == 0).any():
        raise ValueError('Each training fold must contain all three classes.')
    weights = (len(y) / (3 * counts)) ** cfg['balance_power']
    weights *= np.asarray(cfg['factors'])
    sample_weight = weights[y]
    if cfg['model'] == 'catboost':
        model = CatBoostClassifier(
            iterations=cfg['trees'], depth=cfg['depth'], learning_rate=cfg['learning_rate'],
            l2_leaf_reg=cfg['regularization'], loss_function='MultiClass',
            rsm=0.3, border_count=32, bootstrap_type='Bernoulli', subsample=0.8,
            random_seed=42, thread_count=4, verbose=False, allow_writing_files=False)
    else:
        model = XGBClassifier(
            n_estimators=cfg['trees'], max_depth=cfg['depth'], learning_rate=cfg['learning_rate'],
            reg_lambda=cfg['regularization'], objective='multi:softprob', num_class=3,
            colsample_bytree=0.3, subsample=0.8, max_bin=32, tree_method='hist',
            random_state=42, n_jobs=4, verbosity=0)
    return model.fit(x, y, sample_weight=sample_weight)


def probability_scores(model, x):
    return model.predict_proba(x)[:, [list(model.classes_).index(i) for i in range(3)]]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    dev = pd.concat([train.load('train'), train.load('val')], ignore_index=True)
    x, dev_cache = e5.saved_vectors(dev.clean)
    labels = dev.label.to_numpy()
    y = np.array([LABELS.index(s) for s in labels])
    repeats = []
    for repeat in range(3):
        cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42 + repeat)
        repeats.append(list(cv.split(dev, y, dev.group)))
    grid = np.array([[0., i, u] for i in np.arange(-.25, .251, .025)
                     for u in np.arange(-.25, .251, .025)])
    grid = np.unique(np.vstack([grid, [0., 0., 0.]]).round(6), axis=0)
    configs = []
    shapes = [(120, 4, .10, 3., 0., [1., 1., 1.]),
              (120, 4, .10, 3., .5, [1., 1., 1.]),
              (120, 4, .10, 3., 1., [1., 1., 1.]),
              (120, 4, .10, 3., .5, [1., 1.35, 1.]),
              (120, 4, .10, 3., .5, [1., 1., 1.35]),
              (200, 3, .08, 5., .5, [1., 1., 1.]),
              (160, 5, .08, 5., .5, [1., 1., 1.]),
              (200, 4, .10, 8., 1., [1., 1., 1.])]
    for family in ['catboost', 'xgboost']:
        for trees, depth, rate, regularization, power, factors in shapes:
            configs.append({'model': family, 'trees': trees, 'depth': depth,
                            'learning_rate': rate, 'regularization': regularization,
                            'balance_power': power, 'factors': factors})

    start = time.monotonic()
    stage_scores, stage_records = {}, []

    def run_fold_set(cfg, fold_set):
        result = np.empty((len(dev), 3))
        for tr, va in fold_set:
            result[va] = probability_scores(fit(cfg, x[tr], y[tr]), x[va])
        return result

    def rows_for(idx, scores, truth):
        f = e5.offset_search(scores, truth, grid)
        return [{'config_id': idx, 'model': configs[idx]['model'],
                 'inquiry_offset': float(off[1]), 'unspecified_offset': float(off[2]),
                 'complaint_f1': v[0], 'inquiry_f1': v[1], 'unspecified_f1': v[2],
                 'macro_f1': v.mean(), 'target_f1': v[1:].mean()} for off, v in zip(grid, f)]

    for idx, cfg in enumerate(configs):
        stage_scores[idx] = run_fold_set(cfg, repeats[0])
        stage_records.extend(rows_for(idx, stage_scores[idx], y))
        print(f'screen {idx+1}/{len(configs)} {cfg} elapsed={time.monotonic()-start:.0f}s', flush=True)
    screen = pd.DataFrame(stage_records)
    screen.to_csv(OUT / 'screen_trials.csv', index=False)
    finalists = []
    for family in ['catboost', 'xgboost']:
        subset = screen[screen.model == family]
        for order in [['macro_f1', 'target_f1'], ['target_f1', 'macro_f1']]:
            ranking = subset.sort_values(order, ascending=False)
            for idx in ranking.config_id:
                if int(idx) not in finalists:
                    finalists.append(int(idx))
                    break

    repeated_scores, repeated_records = {}, []
    for j, idx in enumerate(finalists):
        repeat_scores = [stage_scores[idx]]
        for repeat in [1, 2]:
            repeat_scores.append(run_fold_set(configs[idx], repeats[repeat]))
        repeated_scores[idx] = np.vstack(repeat_scores)
        repeated_records.extend(rows_for(idx, repeated_scores[idx], np.tile(y, 3)))
        print(f'finalist {j+1}/{len(finalists)} config={idx} elapsed={time.monotonic()-start:.0f}s', flush=True)
    results = pd.DataFrame(repeated_records)
    results.to_csv(OUT / 'finalist_trials.csv', index=False)

    baseline_scores = np.empty((3, len(dev), 3))
    for repeat, fold_set in enumerate(repeats):
        for tr, va in fold_set:
            baseline_scores[repeat, va] = e5.decisions(e5.classifier(e5.BASE, labels[tr]).fit(x[tr], labels[tr]), x[va])
    baseline_pred = np.asarray(LABELS)[np.argmax(baseline_scores.reshape(-1, 3) + e5.BASE_OFFSETS, axis=1)]
    baseline_dev = e5.summary(np.tile(labels, 3), baseline_pred)
    picks = {}
    for family in ['catboost', 'xgboost']:
        subset = results[results.model == family]
        picks[family + '_macro'] = subset.sort_values(['macro_f1', 'target_f1'], ascending=False).iloc[0]
        eligible = subset[subset.complaint_f1 >= baseline_dev['per_class']['شكوى']['f1-score'] - .02]
        picks[family + '_focus'] = (eligible if len(eligible) else subset).sort_values(
            ['target_f1', 'macro_f1'], ascending=False).iloc[0]

    # Selections are fixed before reading the existing test set.
    test = train.load('test')
    xt, test_cache = e5.saved_vectors(test.clean)
    base = e5.classifier(e5.BASE, labels).fit(x, labels)
    base_test = np.asarray(LABELS)[np.argmax(e5.decisions(base, xt) + e5.BASE_OFFSETS, axis=1)]
    evaluation = {'baseline_svm': {'config': e5.BASE, 'offsets': dict(zip(LABELS, e5.BASE_OFFSETS)),
                                   'dev_repeated_oof': baseline_dev,
                                   'dev_each_repeat': [e5.summary(labels, p) for p in np.split(baseline_pred, 3)],
                                   'test': e5.summary(test.label, base_test)}}
    pd.DataFrame({'id': test.id, 'label': test.label, 'prediction': base_test}).to_csv(
        OUT / 'baseline_svm_test_predictions.csv', index=False, encoding='utf-8-sig')
    for name, row in picks.items():
        idx = int(row.config_id)
        off = [0., float(row.inquiry_offset), float(row.unspecified_offset)]
        dev_pred = np.asarray(LABELS)[np.argmax(repeated_scores[idx] + off, axis=1)]
        model = fit(configs[idx], x, y)
        test_pred = np.asarray(LABELS)[np.argmax(probability_scores(model, xt) + off, axis=1)]
        evaluation[name] = {'config': configs[idx], 'probability_offsets': dict(zip(LABELS, off)),
                            'focus_constraint_met': bool(row.complaint_f1 >= baseline_dev['per_class']['شكوى']['f1-score'] - .02),
                            'dev_repeated_oof': e5.summary(np.tile(labels, 3), dev_pred),
                            'dev_each_repeat': [e5.summary(labels, p) for p in np.split(dev_pred, 3)],
                            'test': e5.summary(test.label, test_pred)}
        pd.DataFrame({'id': test.id, 'label': test.label, 'prediction': test_pred}).to_csv(
            OUT / f'{name}_test_predictions.csv', index=False, encoding='utf-8-sig')
    report = {'method': 'screen on one grouped 5-fold CV; choose two finalists per algorithm; evaluate 3 grouped CV repeats; select using development only',
              'selection': 'per algorithm: max macro F1, and max average inquiry/unspecified F1 with complaint F1 at most .02 below baseline when possible',
              'caveat': 'The test set has been used in previous evaluations; repeated OOF predictions are not independent.',
              'encoder': train.MODEL_ID, 'revision': train.REVISION, 'catboost_version': catboost.__version__,
              'xgboost_version': xgboost.__version__, 'dev_cache': str(dev_cache), 'test_cache': str(test_cache),
              'dev_count': len(dev), 'test_count': len(test), 'configs': configs, 'finalist_ids': finalists,
              'offsets_per_config': len(grid), 'screen_trials': len(screen), 'finalist_trials': len(results),
              'labels_order': LABELS, 'evaluation': evaluation}
    (OUT / 'results.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    for name, result in evaluation.items():
        print(name, 'dev macro', round(result['dev_repeated_oof']['macro_f1'], 4),
              'test macro', round(result['test']['macro_f1'], 4), flush=True)


if __name__ == '__main__':
    main()
