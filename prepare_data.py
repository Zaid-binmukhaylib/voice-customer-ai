import pandas as pd

import config
from services.preprocessing import clean_text


def run(path=None):
    path = path or config.TWEETS_CSV
    df = pd.read_csv(path)
    before = len(df)

    df["clean_text"] = df["text"].apply(clean_text)

    empty = df["clean_text"].str.strip() == ""
    df = df[~empty]

    dup = df.duplicated(subset=["author_username", "clean_text"], keep="first")
    df = df[~dup]

    df.to_csv(path, index=False, encoding="utf-8-sig")

    print(f"نُظِّفت البيانات: من {before} إلى {len(df)} صف")
    print(f"   حُذف فارغ  : {int(empty.sum())}")
    print(f"   حُذف مكرر  : {int(dup.sum())}")
    return df


if __name__ == "__main__":
    run()
