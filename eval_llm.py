import argparse
import difflib
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
from sklearn.metrics import f1_score

import config
import train as ml
from pipeline import FATAL, RETRIES, OutOfCredit
from services.llm_service import ask
from services.preprocessing import clean_text

THINKING = False
PROMPT_FILE = "prompt_eval_3class.txt"
RUN_NAME = "v2"
MAX_WORKERS = 5
BATCH = 25

PROMPT = (config.BASE_DIR / "prompts" / PROMPT_FILE).read_text(encoding="utf-8")
SYSTEM = PROMPT if THINKING else PROMPT + "\n\n/no_think"
MODE = "think" if THINKING else "nothink"
RESULTS_CSV = (
    config.BASE_DIR
    / "output"
    / f"llm_eval_{config.LLM_MODEL.split('/')[-1]}_{MODE}{'_' + RUN_NAME if RUN_NAME else ''}.csv"
)
COLUMNS = ["id", "split", "label", "pred", "raw", "error"]
LABELS = ml.LABELS
THINK_BLOCK = re.compile(r"<think>.*?</think>", re.DOTALL)


def load_tweets():
    parts = []
    for name in ["train", "val", "test"]:
        part = ml.load(name)
        part["split"] = name
        parts.append(part)
    return pd.concat(parts, ignore_index=True)


def load_results():
    if not RESULTS_CSV.exists():
        return pd.DataFrame(columns=COLUMNS)
    return pd.read_csv(RESULTS_CSV, dtype=str, keep_default_na=False)


def save_results(results):
    RESULTS_CSV.parent.mkdir(exist_ok=True)
    pd.DataFrame(list(results.values()), columns=COLUMNS).to_csv(
        RESULTS_CSV, index=False, encoding="utf-8-sig"
    )


def parse_label(raw):
    text = THINK_BLOCK.sub("", raw)
    data = json.loads(text[text.find("{") : text.rfind("}") + 1])
    value = str(data.get("label") or data.get("category") or "").strip()
    match = difflib.get_close_matches(value, LABELS, n=1, cutoff=0.75)
    if not match:
        raise ValueError(f"invalid label: {value!r}")
    return match[0]


def classify(row):
    out = {c: "" for c in COLUMNS}
    out.update(id=row["id"], split=row["split"], label=row["label"])
    tweet = clean_text(row["text"])

    for _ in range(RETRIES):
        try:
            raw = ask(SYSTEM, tweet)
            out["raw"] = THINK_BLOCK.sub("", raw).strip()[:200]
            out["pred"] = parse_label(raw)
            out["error"] = ""
            return out
        except Exception as exc:
            if "data_inspection_failed" in str(exc):
                out["error"] = "rejected by content filter"
                return out
            if FATAL.search(str(exc)):
                raise OutOfCredit(str(exc)[:150]) from exc
            out["error"] = f"{type(exc).__name__}: {exc}"[:120]
    return out


def run_llm(tweets, limit=None):
    prev = load_results()
    done = set(prev.loc[prev["pred"].isin(LABELS), "id"])
    todo = tweets[~tweets["id"].isin(done)]
    if limit:
        todo = todo.head(limit)

    print(f"LLM: {config.LLM_MODEL} (thinking {'on' if THINKING else 'off'})")
    print(f"done {len(done)} | to classify {len(todo)} | total {len(tweets)}")

    results = {r["id"]: r for r in prev.to_dict("records")}
    rows = todo.to_dict("records")
    processed = 0
    started = time.time()
    try:
        for start in range(0, len(rows), BATCH):
            with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
                for out in pool.map(classify, rows[start : start + BATCH]):
                    results[out["id"]] = out
                    processed += 1
            save_results(results)
            print(f"   {processed}/{len(rows)}...", end="\r")
    except OutOfCredit as exc:
        save_results(results)
        print()
        print("Stopped: out of credit or auth failed. Progress is saved; rerun to resume.")
        print(f"   {exc}")

    if processed:
        took = time.time() - started
        print(f"\nClassified {processed} tweets in {took:.0f}s ({took / processed:.1f}s each)")
    failed = [r for r in results.values() if r["pred"] not in LABELS]
    if failed:
        print(f"{len(failed)} failed, rerun to retry. e.g. {failed[0]['error']}")
    print(f"Results: {RESULTS_CSV}")


def compare(df, title):
    both = df[df["llm"].notna()]
    missing = len(df) - len(both)

    print()
    print(f"== {title}: {len(both)} tweets")
    if missing:
        print(f"   {missing} not classified by the LLM yet, excluded from both")
    if both.empty:
        return

    y = both["label"]
    rows = []
    for col in ["ml", "llm"]:
        per_class = f1_score(y, both[col], labels=LABELS, average=None, zero_division=0)
        rows.append([ml.macro_f1(y, both[col]), (both[col] == y).mean() * 100, *per_class])
    table = pd.DataFrame(rows, index=["ML", "LLM"], columns=["Macro-F1", "acc %", *LABELS])
    print(table.round(3).to_string())

    ml.print_report(y, both["llm"], f"LLM on {title}")

    ml_ok = both["ml"] == y
    llm_ok = both["llm"] == y
    print()
    print(f"both right {(ml_ok & llm_ok).sum()} | ML only {(ml_ok & ~llm_ok).sum()} | "
          f"LLM only {(~ml_ok & llm_ok).sum()} | both wrong {(~ml_ok & ~llm_ok).sum()}")


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, help="classify only this many (for a quick try)")
    parser.add_argument("--test", action="store_true", help="also compare on test")
    args = parser.parse_args(argv)

    tweets = load_tweets()
    run_llm(tweets, args.limit)

    results = load_results()
    llm = results[results["pred"].isin(LABELS)].set_index("id")["pred"]

    dev = tweets[tweets["split"] != "test"].reset_index(drop=True)
    c = {"lr": ml.LR_C, "svm": ml.SVM_C}.get(ml.MODEL)
    print(f"\nML from train.py: {ml.MODEL_ID} + {ml.MODEL_NAMES.get(ml.MODEL, ml.MODEL)} (C = {c})")
    ml.CV_REPEATS = 1
    dev["ml"] = ml.cross_validate(dev)[3]
    dev["llm"] = dev["id"].map(llm)
    compare(dev, "train+val")

    if args.test:
        test = tweets[tweets["split"] == "test"].reset_index(drop=True)
        model = ml.build_model().fit(dev["clean"], dev["label"])
        test["ml"] = model.predict(test["clean"])
        test["llm"] = test["id"].map(llm)
        compare(test, "test")


if __name__ == "__main__":
    main()
