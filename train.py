import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer
from sklearn.svm import LinearSVC
from sklearn.utils.class_weight import compute_class_weight

import config
from services.ml_classifier import EMBEDDING_DIM, MODEL_ID, REVISION, encode

MODEL = "svm"
CLASS_WEIGHT = "balanced"

LR_C = 1.0
LR_MAX_ITER = 2000

SVM_C = 0.6
SVM_MAX_ITER = 5000
SVM_CLASS_WEIGHT_FACTORS = {"شكوى": 1.25, "استفسار": 1.0, "غير محدد": 1.0}
SVM_CLASS_OFFSETS = {"شكوى": 0.0, "استفسار": -0.02, "غير محدد": -0.23}

CV_FOLDS = 5
CV_REPEATS = 3

SPLIT_DIR = config.BASE_DIR / "data" / "ml" / "split"
PREDICTIONS_CSV = config.BASE_DIR / "output" / "ml_predictions.csv"
EMBEDDINGS_DIR = config.BASE_DIR / "output" / "ml_embeddings"
MODEL_NAMES = {"lr": "Logistic Regression", "svm": "Linear SVM"}
LABELS = ["شكوى", "استفسار", "غير محدد"]
SEED = 42


class AdjustedLinearSVC(LinearSVC):
    """Apply the selected class weight factors and decision offsets."""

    def fit(self, X, y, sample_weight=None):
        class_weight = self.class_weight
        if class_weight == "balanced":
            classes = np.unique(y)
            weights = compute_class_weight("balanced", classes=classes, y=np.asarray(y))
            self.class_weight = {
                label: weight * SVM_CLASS_WEIGHT_FACTORS[label]
                for label, weight in zip(classes, weights)
            }
        try:
            super().fit(X, y, sample_weight=sample_weight)
        finally:
            self.class_weight = class_weight
        self.intercept_ += np.array([SVM_CLASS_OFFSETS[label] for label in self.classes_])
        return self


def load(name):
    return pd.read_csv(SPLIT_DIR / f"{name}.csv", dtype=str, keep_default_na=False)


def cached_encode(texts):
    texts = list(texts)
    # Bump this version if tokenization or pooling changes.
    cache_key = json.dumps([1, MODEL_ID, REVISION, texts], ensure_ascii=False)
    digest = hashlib.sha256(cache_key.encode("utf-8")).hexdigest()
    path = EMBEDDINGS_DIR / f"{digest}.npy"

    try:
        vectors = np.load(path, allow_pickle=False)
    except (OSError, ValueError, EOFError):
        pass
    else:
        if vectors.shape == (len(texts), EMBEDDING_DIM) and vectors.dtype == np.float32:
            if np.isfinite(vectors).all():
                print(f"Reusing saved E5 embeddings for {len(texts)} texts.")
                return vectors

    print(f"Encoding {len(texts)} texts with {MODEL_ID}...", flush=True)
    vectors = encode(texts)
    EMBEDDINGS_DIR.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=EMBEDDINGS_DIR) as directory:
        staged = Path(directory) / path.name
        np.save(staged, vectors, allow_pickle=False)
        staged.replace(path)
    return vectors


def build_model():
    return Pipeline([("features", FunctionTransformer(cached_encode)), ("clf", build_classifier())])


def build_classifier():
    if MODEL == "lr":
        return LogisticRegression(C=LR_C, class_weight=CLASS_WEIGHT, max_iter=LR_MAX_ITER)
    if MODEL == "svm":
        return AdjustedLinearSVC(C=SVM_C, class_weight=CLASS_WEIGHT, max_iter=SVM_MAX_ITER, random_state=SEED)
    raise SystemExit(f'MODEL must be "lr" or "svm", got {MODEL!r}')


def macro_f1(y, pred):
    return f1_score(y, pred, labels=LABELS, average="macro", zero_division=0)


def cross_validate(dev, embeddings=None, repeats=None):
    x = cached_encode(dev["clean"]) if embeddings is None else embeddings
    y = dev["label"]
    repeats = CV_REPEATS if repeats is None else repeats
    train_scores, val_scores, class_scores = [], [], []
    oof = np.empty(len(dev), dtype=object)

    total = CV_FOLDS * repeats
    for repeat in range(repeats):
        folds = StratifiedGroupKFold(n_splits=CV_FOLDS, shuffle=True, random_state=SEED + repeat)
        for fold, (tr, va) in enumerate(folds.split(dev, y, dev["group"]), 1):
            print(f"  fold {repeat * CV_FOLDS + fold}/{total}...", end="\r")
            model = build_classifier().fit(x[tr], y.iloc[tr])
            pred = model.predict(x[va])

            train_scores.append(macro_f1(y.iloc[tr], model.predict(x[tr])))
            val_scores.append(macro_f1(y.iloc[va], pred))
            class_scores.append(
                f1_score(y.iloc[va], pred, labels=LABELS, average=None, zero_division=0)
            )
            if repeat == 0:
                oof[va] = pred

    print(" " * 30, end="\r")
    return np.array(train_scores), np.array(val_scores), np.array(class_scores), oof


def print_report(y, pred, title):
    print()
    print(f"== {title} — Macro-F1: {macro_f1(y, pred):.3f}")
    print(classification_report(y, pred, labels=LABELS, digits=3, zero_division=0))

    cm = pd.DataFrame(
        confusion_matrix(y, pred, labels=LABELS),
        index=[f"true {l}" for l in LABELS],
        columns=[f"pred {l}" for l in LABELS],
    )
    print("Confusion matrix:")
    print(cm.to_string())


def predict_all():
    dev = pd.concat([load("train"), load("val")], ignore_index=True)
    test = load("test")

    dev_vectors = cached_encode(dev["clean"])
    test_vectors = cached_encode(test["clean"])
    dev["ml"] = cross_validate(dev, dev_vectors, repeats=1)[3]
    classifier = build_classifier().fit(dev_vectors, dev["label"])
    test["ml"] = classifier.predict(test_vectors)

    dev["split"], test["split"] = "dev", "test"
    out = pd.concat([dev, test], ignore_index=True)[["id", "split", "label", "ml"]]
    PREDICTIONS_CSV.parent.mkdir(exist_ok=True)
    out["encoder_revision"] = REVISION
    with TemporaryDirectory(dir=PREDICTIONS_CSV.parent) as directory:
        csv_tmp = Path(directory) / PREDICTIONS_CSV.name
        out.to_csv(csv_tmp, index=False, encoding="utf-8-sig")
        csv_tmp.replace(PREDICTIONS_CSV)
    print(f"Saved {len(out)} predictions to {PREDICTIONS_CSV}")
    print(f"test Macro-F1 ({len(test)} tweets): {macro_f1(test['label'], test['ml']):.3f}")


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--test", action="store_true", help="final score on test")
    parser.add_argument("--predict", action="store_true", help="save predictions for the app")
    args = parser.parse_args(argv)

    if args.predict:
        predict_all()
        return

    dev = pd.concat([load("train"), load("val")], ignore_index=True)
    c = {"lr": LR_C, "svm": SVM_C}.get(MODEL)
    print(f"{MODEL_ID} + {MODEL_NAMES.get(MODEL, MODEL)} (C = {c}) — CV on {len(dev)} tweets, {CV_FOLDS} folds x {CV_REPEATS} repeats")

    test = load("test") if args.test else None
    dev_vectors = cached_encode(dev["clean"])
    train_scores, val_scores, class_scores, oof = cross_validate(dev, dev_vectors)

    print()
    print(f"train Macro-F1: {train_scores.mean():.3f} ± {train_scores.std():.3f}")
    print(f"val   Macro-F1: {val_scores.mean():.3f} ± {val_scores.std():.3f}")
    for label, mean, std in zip(LABELS, class_scores.mean(axis=0), class_scores.std(axis=0)):
        print(f"  {label:<9} {mean:.3f} ± {std:.3f}")

    gap = train_scores.mean() - val_scores.mean()
    if gap > 0.15:
        verdict = "overfitting: try smaller C"
    elif val_scores.mean() < 0.6:
        verdict = "underfitting: try larger C"
    else:
        verdict = "ok"
    print(f"gap: {gap:.3f} ({verdict})")

    print_report(dev["label"], oof, "out-of-fold (dev)")

    if args.test:
        model = build_classifier().fit(dev_vectors, dev["label"])
        test_vectors = cached_encode(test["clean"])
        print_report(test["label"], model.predict(test_vectors), "test")


if __name__ == "__main__":
    main()
