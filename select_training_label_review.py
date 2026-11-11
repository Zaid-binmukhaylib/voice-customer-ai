"""Select a diverse human-review queue from development data using cached E5 vectors."""

import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

import config
from services.ml_classifier import MODEL_ID, REVISION
from services import taxonomy


def cached_vectors(frame):
    key = json.dumps([1, MODEL_ID, REVISION, list(frame["clean"])], ensure_ascii=False)
    path = config.BASE_DIR / "output/ml_embeddings" / (
        hashlib.sha256(key.encode("utf-8")).hexdigest() + ".npy"
    )
    if not path.exists():
        raise FileNotFoundError(f"Existing embeddings required: {path}")
    vectors = np.load(path, allow_pickle=False)
    assert vectors.shape == (len(frame), 1024) and np.isfinite(vectors).all()
    return vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12)


def main():
    root = config.BASE_DIR
    folder = root / "output/prompt1_controlled"
    queue_path = folder / "training_review_50.csv"
    if queue_path.exists():
        queue = pd.read_csv(queue_path, dtype=str, keep_default_na=False)
        print("Existing review queue preserved.")
    else:
        parts = []
        for split in ["train", "val"]:
            part = pd.read_csv(root / f"data/ml/split/{split}.csv", dtype=str,
                               keep_default_na=False)
            part["source_split"] = split
            parts.append(part)
        dev = pd.concat(parts, ignore_index=True)
        test = pd.read_csv(root / "data/ml/split/test.csv", dtype=str, keep_default_na=False)
        assert len(set(dev.id)) == len(dev) and not set(dev.id).intersection(test.id)
        frozen = json.loads((folder / "inputs.json").read_text(encoding="utf-8"))
        old = {row["id"]: row["label"] for row in frozen}
        review = pd.read_csv(folder / "human_review.csv", dtype=str, keep_default_na=False)
        seeds = review[review.apply(lambda r: r.reviewed_label != old[r.id], axis=1)]
        assert len(seeds) == 12
        x, xt = cached_vectors(dev), cached_vectors(test)
        seed_indexes = [test.index[test.id == rid][0] for rid in seeds.id]
        similarities = x @ xt[seed_indexes].T
        selected, used_authors = [], Counter()
        seed_counts = Counter()
        split_counts = Counter()
        # Prioritize similarity, with a small bonus for labels differing from the
        # human-reviewed example; neither case automatically implies a wrong label.
        mismatch = dev.label.to_numpy()[:, None] != seeds.reviewed_label.to_numpy()[None, :]
        priority = similarities + 0.06 * mismatch
        for turn in range(50):
            # Rotate across all twelve corrected examples for topic diversity.
            seed = turn % len(seeds)
            split = "val" if turn % 5 == 4 else "train"
            stratum = [taxonomy.INQUIRY, taxonomy.COMPLAINT, taxonomy.UNSPECIFIED][turn % 3]
            score = priority[:, seed].copy()
            if selected:
                score -= 0.22 * (x @ x[selected].T).max(axis=1)
            allowed = dev.source_split.eq(split).to_numpy(copy=True)
            allowed &= dev.label.eq(stratum).to_numpy()
            allowed &= ~dev.index.isin(selected)
            if selected:
                allowed &= (x @ x[selected].T).max(axis=1) < 0.94
            allowed &= np.array([used_authors[a] < 2 for a in dev.author_username])
            if not allowed.any():
                raise ValueError("Not enough diverse candidates for requested split.")
            score[~allowed] = -np.inf
            idx = int(score.argmax())
            selected.append(idx)
            used_authors[dev.iloc[idx].author_username] += 1
            seed_counts[seed] += 1
            split_counts[split] += 1
        rows = []
        for number, idx in enumerate(selected, 1):
            row = dev.iloc[idx]
            seed = (number - 1) % len(seeds)
            rows.append({
                "number": number, "id": row.id, "source_split": row.source_split,
                "text": row.text, "original_label": row.label, "reviewed_label": "",
                "similar_to_reviewed_id": seeds.iloc[seed].id,
                "similarity": round(float(similarities[idx, seed]), 6),
                "review_reason": "semantic similarity to a human-corrected example; review required",
            })
        queue = pd.DataFrame(rows)
        assert len(queue) == 50 and queue.id.nunique() == 50
        queue.to_csv(queue_path, index=False, encoding="utf-8-sig")
        (folder / "training_review_selection.json").write_text(json.dumps({
            "method": "cached E5 cosine similarity plus diversity penalty and author cap",
            "label_stratification": "Rotate across all three original labels to diversify review.",
            "review_seeds": list(seeds.id), "split_counts": dict(split_counts),
            "labels_changed_automatically": False,
            "note": "Candidates are not confirmed errors. No test examples included.",
        }, ensure_ascii=False, indent=2), encoding="utf-8")
    for row in queue.head(10).itertuples():
        print(f"\n{row.number}. {row.text}")


if __name__ == "__main__":
    main()
