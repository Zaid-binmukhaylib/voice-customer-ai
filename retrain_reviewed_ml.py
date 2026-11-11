"""Retrain the existing SVM and compare all three models on reviewed test labels."""

import hashlib
import json
import shutil
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

import analytics
import config
import train as ml
from compare_prompt1_models import experiment_lock, load_results, parse_category, write_json
from services.preprocessing import clean_text


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    root = config.BASE_DIR
    base = root / "output/prompt1_controlled"
    out = base / ("retrained_ml_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%f"))
    out.mkdir(parents=True)
    parts = [ml.load("train"), ml.load("val")]
    dev = pd.concat(parts, ignore_index=True)
    test = ml.load("test")
    assert len(dev) == 848 and len(test) == 94
    assert dev.id.is_unique and test.id.is_unique and not set(dev.id) & set(test.id)
    inputs = json.loads((base / "inputs.json").read_text(encoding="utf-8"))
    frozen = {r["id"]: r for r in inputs}
    assert set(test.id) == set(frozen)
    assert all(frozen[r.id]["text"] == r.text and
               frozen[r.id]["input"] == clean_text(r.text) for r in test.itertuples())
    full = pd.read_csv(root / "data/ml/labeled_final.csv", dtype=str,
                       keep_default_na=False).set_index("id")
    for frame in [dev, test]:
        assert list(full.loc[frame.id, "label"]) == list(frame.label)
    review = pd.read_csv(base / "training_review_50.csv", dtype=str, keep_default_na=False)
    assert len(review) == 50 and review.reviewed_label.ne("").all()
    assert set(review.id) <= set(dev.id)
    indexed_dev = dev.set_index("id")
    assert all(indexed_dev.loc[r.id, "label"] == r.reviewed_label for r in review.itertuples())
    paths = [root / f"data/ml/split/{name}.csv" for name in ["train", "val", "test"]]
    hashes = {str(path): sha(path) for path in paths}
    for path in paths:
        shutil.copy2(path, out / path.name)
    shutil.copy2(root / "train.py", out / "train_snapshot.py")
    old = pd.read_csv(root / "output/ml_predictions.csv", dtype=str, keep_default_na=False)
    old_test = old[old.split == "test"].set_index("id")
    assert set(old_test.index) == set(test.id)
    before_accuracy = float((old_test.loc[test.id, "ml"].to_numpy() == test.label.to_numpy()).mean())

    def prohibit_encoder(*args, **kwargs):
        raise RuntimeError("Missing embeddings: E5 recomputation is disabled for this run.")

    ml.encode = prohibit_encoder
    vectors = ml.cached_encode(dev.clean)
    test_vectors = ml.cached_encode(test.clean)
    print("Inputs verified: 848 development rows, same 94 test IDs; cached E5 only.", flush=True)
    train_scores, val_scores, _, oof = ml.cross_validate(dev, vectors)
    model = ml.build_model().fit(dev.clean, dev.label)
    pred = model.predict(test.clean)
    joblib.dump(model, out / "ml_model.joblib")
    restored = joblib.load(out / "ml_model.joblib")
    assert np.array_equal(restored.predict(test.clean), pred)
    assert np.array_equal(model.named_steps["clf"].predict(test_vectors), pred)
    dev["ml"], test["ml"] = oof, pred
    dev["split"], test["split"] = "dev", "test"
    predictions = pd.concat([dev, test], ignore_index=True)[["id", "split", "label", "ml"]]
    predictions["encoder_revision"] = ml.REVISION
    predictions.to_csv(out / "ml_predictions.csv", index=False, encoding="utf-8-sig")

    raw = load_results(base)
    spec = json.loads((base / "manifest.json").read_text(encoding="utf-8"))["specification"]
    comparison = test[["id", "text", "label", "ml"]].rename(columns={"ml": "ML"}).copy()
    metrics = {}
    for name in spec["models"]:
        rows = [r for r in raw if r["model"] == name]
        assert len(rows) == 94 and len({r["id"] for r in rows}) == 94
        assert {r["id"] for r in rows} == set(test.id)
        assert all(r["returned_model"] == name for r in rows)
        mapped = {}
        for row in rows:
            try:
                mapped[row["id"]] = parse_category(row["raw"], strip_whitespace=True)
            except (ValueError, KeyError, TypeError):
                mapped[row["id"]] = ""
        comparison[name] = comparison.id.map(mapped)
    for name in ["ML"] + spec["models"]:
        values = comparison[name]
        metrics[name] = {
            "n": 94, "correct": int((values == comparison.label).sum()),
            "accuracy_pct": round(100 * accuracy_score(comparison.label, values), 2),
            "macro_f1": round(f1_score(comparison.label, values, labels=ml.LABELS,
                                      average="macro", zero_division=0), 4),
            "invalid": int(values.eq("").sum()),
            "confusion_labels": ml.LABELS + [""],
            "confusion_matrix": confusion_matrix(comparison.label, values,
                                                  labels=ml.LABELS + [""]).tolist(),
        }
    comparison.to_csv(out / "three_model_comparison.csv", index=False, encoding="utf-8-sig")
    report = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "verification": {"same_94_test_ids_all_models": True,
                         "same_current_human_labels": True, "test_excluded_from_training": True,
                         "svm_settings_match_current_train_py": True, "e5_recomputed": False,
                         "saved_model_reload_predictions_match": True},
        "svm_settings": {"C": ml.SVM_C, "max_iter": ml.SVM_MAX_ITER,
                         "class_weight": ml.CLASS_WEIGHT,
                         "class_weight_factors": ml.SVM_CLASS_WEIGHT_FACTORS,
                         "class_offsets": ml.SVM_CLASS_OFFSETS},
        "development_rows": len(dev), "cv_folds": ml.CV_FOLDS,
        "cv_repeats": ml.CV_REPEATS,
        "cv_macro_f1_mean": float(val_scores.mean()),
        "cv_macro_f1_std": float(val_scores.std()),
        "train_macro_f1_mean": float(train_scores.mean()),
        "previous_ml_accuracy_on_current_labels_pct": round(100 * before_accuracy, 2),
        "metrics": metrics,
        "notes": ["Qwen and DeepSeek reuse saved Prompt 1 responses, with whitespace stripped.",
                  "ML uses its existing normalized text; LLMs use their frozen cleaned text.",
                  "Test labels were manually revised after inspecting errors; this is not a new blind test.",
                  "DeepSeek's empty truncated response is counted as incorrect."],
        "input_hashes": hashes,
    }
    write_json(out / "report.json", report)
    assert all(sha(path) == hashes[str(path)] for path in paths)
    before = out / "before"
    before.mkdir()
    for name in ["ml_model.joblib", "ml_predictions.csv", "summary.json", "run_metadata.json"]:
        path = root / "output" / name
        if path.exists():
            shutil.copy2(path, before / name)
    for name in ["ml_model.joblib", "ml_predictions.csv"]:
        target = root / "output" / name
        staged = target.with_suffix(target.suffix + ".reviewed-update")
        shutil.copy2(out / name, staged)
        staged.replace(target)
    write_json(root / "output/summary.json", analytics.compute())
    metadata_path = root / "output/run_metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8")) if metadata_path.exists() else {}
    metadata.update(ml_retrained_from=str(out), ml_retrained_at=report["created_at"],
                    labels_sha256=sha(root / "data/ml/labeled_final.csv"))
    write_json(metadata_path, metadata)
    status_path = base / "training_review_status.json"
    status = json.loads(status_path.read_text(encoding="utf-8"))
    status.update(model_requires_retraining=False, predictions_not_regenerated=False,
                  retrained_model_report=str(out / "report.json"))
    write_json(status_path, status)
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    print(f"Saved and published: {out}", flush=True)


if __name__ == "__main__":
    with experiment_lock(config.BASE_DIR / "output/prompt1_controlled"):
        main()
