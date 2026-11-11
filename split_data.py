import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import StratifiedGroupKFold

import config

NEAR_DUP_SIM = 0.8
NEAR_DUP_MIN_WORDS = 6
SEED = 42

ML_DIR = config.BASE_DIR / "data" / "ml"
SPLIT_DIR = ML_DIR / "split"
COLUMNS = ["id", "clean", "label", "author_username", "group", "text"]


class Groups:
    def __init__(self):
        self.parent = {}

    def find(self, x):
        self.parent.setdefault(x, x)
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a, b):
        self.parent[self.find(a)] = self.find(b)


def near_duplicate_pairs(texts):
    matrix = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5)).fit_transform(texts)
    sim = cosine_similarity(matrix)
    np.fill_diagonal(sim, 0)
    long_enough = (texts.str.split().str.len() >= NEAR_DUP_MIN_WORDS).to_numpy()
    rows, cols = np.where(np.triu(sim >= NEAR_DUP_SIM))
    return [(a, b) for a, b in zip(rows, cols) if long_enough[a] and long_enough[b]]


def main():
    df = pd.read_csv(ML_DIR / "labeled_final.csv", dtype=str, keep_default_na=False)
    before = len(df)

    conflicts = df.groupby("clean")["label"].nunique()
    conflicts = conflicts[conflicts > 1].index.tolist()
    if conflicts:
        raise SystemExit(f"Same text with different labels, fix them first:\n{conflicts}")

    df = df.drop_duplicates("clean").reset_index(drop=True)
    print(f"Dropped {before - len(df)} exact duplicates, {len(df)} tweets left")

    groups = Groups()
    for i, author in enumerate(df["author_username"]):
        groups.union(("row", i), ("author", author))
    pairs = near_duplicate_pairs(df["clean"])
    for a, b in pairs:
        groups.union(("row", a), ("row", b))
    roots = [groups.find(("row", i)) for i in range(len(df))]
    df["group"] = pd.factorize(pd.Series([f"{kind}:{key}" for kind, key in roots]))[0]
    print(f"{df['author_username'].nunique()} authors, {len(pairs)} near-duplicate pairs, {df['group'].nunique()} groups")

    sgkf = StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=SEED)
    folds = [idx for _, idx in sgkf.split(df, df["label"], df["group"])]
    parts = {"test": df.iloc[folds[0]], "val": df.iloc[folds[1]]}
    parts["train"] = df.drop(index=parts["test"].index.union(parts["val"].index))

    SPLIT_DIR.mkdir(parents=True, exist_ok=True)
    for name, part in parts.items():
        part[COLUMNS].to_csv(SPLIT_DIR / f"{name}.csv", index=False, encoding="utf-8-sig")

    print()
    table = pd.DataFrame({n: p["label"].value_counts() for n, p in parts.items()}).T
    table = table.loc[["train", "val", "test"]].fillna(0).astype(int)
    table["total"] = table.sum(axis=1)
    table["%"] = (table["total"] / len(df) * 100).round(1)
    print(table.to_string())

    split_of = pd.Series("", index=df.index)
    for name, part in parts.items():
        split_of[part.index] = name
    leaked = sum(split_of[a] != split_of[b] for a, b in pairs)
    print()
    print("Leak check (should all be 0):")
    for a, b in [("train", "val"), ("train", "test"), ("val", "test")]:
        authors = set(parts[a]["author_username"]) & set(parts[b]["author_username"])
        texts = set(parts[a]["clean"]) & set(parts[b]["clean"])
        print(f"  {a}/{b}: shared authors {len(authors)}, shared texts {len(texts)}")
    print(f"  near-duplicate pairs split across files: {leaked}")


if __name__ == "__main__":
    main()
