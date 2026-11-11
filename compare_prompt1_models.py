"""Paired Prompt 1 evaluation with frozen inputs and resumable results."""

import argparse
import hashlib
import json
import os
import tempfile
import time
from contextlib import contextmanager
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from openai import OpenAI
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

import config
from services import taxonomy
from services.preprocessing import clean_text


def parse_category(raw, *, strip_whitespace=False):
    data = json.loads(raw[raw.index("{"):raw.rindex("}") + 1])
    value = data["category"]
    if strip_whitespace and isinstance(value, str):
        value = value.strip()
    if value not in taxonomy.CATEGORIES:
        raise ValueError("Invalid category")
    return value


def digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def write_json(path, value):
    write_text(path, json.dumps(value, ensure_ascii=False, indent=2))


def write_text(path, content):
    # Unique temporary files prevent concurrent saves from sharing a .tmp path.
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                     prefix=path.name + ".", suffix=".tmp",
                                     delete=False) as handle:
        handle.write(content)
        handle.flush()
        os.fsync(handle.fileno())
        temp = Path(handle.name)
    try:
        for attempt in range(10):
            try:
                temp.replace(path)
                return
            except PermissionError:
                if attempt == 9:
                    raise
                time.sleep(0.2 * (attempt + 1))
    finally:
        temp.unlink(missing_ok=True)


@contextmanager
def experiment_lock(folder):
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "run.lock").open("a+b") as handle:
        if handle.tell() == 0:
            handle.write(b"0")
            handle.flush()
        handle.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            raise SystemExit("This experiment is already running. Wait for that process to finish.") from None
        try:
            yield
        finally:
            handle.seek(0)
            if os.name == "nt":
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def save_response(folder, results, response):
    # The append-only journal preserves paid responses even if snapshot replacement fails.
    with (folder / "responses.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(response, ensure_ascii=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    results.append(response)
    write_json(folder / "results.json", results)


def load_results(folder):
    path = folder / "results.json"
    results = json.loads(path.read_text(encoding="utf-8")) if path.exists() else []
    journal = folder / "responses.jsonl"
    if journal.exists():
        lines = journal.read_text(encoding="utf-8").splitlines()
        for index, line in enumerate(lines):
            try:
                results.append(json.loads(line))
            except json.JSONDecodeError:
                if index != len(lines) - 1:
                    raise
                raise ValueError("Incomplete journal line; preserve and repair responses.jsonl before resuming.")
    return list({(r["model"], r["id"]): r for r in results}.values())


def prepare(folder, models):
    test = pd.read_csv(
        config.BASE_DIR / "data/ml/split/test.csv", dtype=str, keep_default_na=False
    )
    if test["id"].duplicated().any() or not test["label"].isin(taxonomy.CATEGORIES).all():
        raise ValueError("Test IDs must be unique and labels must be valid.")
    inputs = [
        {"id": row.id, "label": row.label, "text": row.text,
         "input": clean_text(row.text)}
        for row in test.itertuples()
    ]
    prompt = (config.BASE_DIR / "prompts/prompt_1_classify.txt").read_text(
        encoding="utf-8"
    ) + "\n\n/no_think"
    specification = {
        "models": models,
        "base_url": config.LLM_BASE_URL,
        "temperature": 0,
        "max_tokens": 4096,
        "labels": taxonomy.CATEGORIES,
        "prompt_sha256": digest(prompt),
        "inputs_sha256": digest(json.dumps(inputs, ensure_ascii=False, sort_keys=True)),
        "count": len(inputs),
        "parser": "strict category; invalid output is an error, no label correction",
    }
    folder.mkdir(parents=True, exist_ok=True)
    manifest = folder / "manifest.json"
    if manifest.exists():
        previous = json.loads(manifest.read_text(encoding="utf-8"))
        if previous["specification"] != specification:
            raise ValueError("Experiment changed. Use a new --output folder.")
        # Resume the exact saved input strings, not recomputed preprocessing.
        inputs = json.loads((folder / "inputs.json").read_text(encoding="utf-8"))
        prompt = (folder / "prompt.txt").read_text(encoding="utf-8")
        if digest(prompt) != specification["prompt_sha256"] or digest(
            json.dumps(inputs, ensure_ascii=False, sort_keys=True)
        ) != specification["inputs_sha256"]:
            raise ValueError("Saved experiment inputs or prompt were modified.")
    else:
        write_json(folder / "inputs.json", inputs)
        (folder / "prompt.txt").write_text(prompt, encoding="utf-8")
        write_json(manifest, {
            "created_at": datetime.now(timezone.utc).isoformat(),
            "specification": specification,
        })
    return inputs, prompt, specification


def classify(client, model, row, prompt, spec):
    start = time.perf_counter()
    response = client.chat.completions.create(
        model=model,
        messages=[{"role": "system", "content": prompt},
                  {"role": "user", "content": row["input"]}],
        temperature=spec["temperature"],
        max_tokens=spec["max_tokens"],
    )
    raw = response.choices[0].message.content or ""
    pred, error = "", ""
    try:
        pred = parse_category(raw)
    except (ValueError, KeyError, TypeError) as exc:
        pred, error = "", str(exc)
    return {
        "model": model, "returned_model": response.model,
        "id": row["id"], "label": row["label"], "pred": pred,
        "raw": raw, "error": error,
        "finish_reason": response.choices[0].finish_reason,
        "seconds": round(time.perf_counter() - start, 3),
        "usage": response.usage.model_dump() if response.usage else None,
    }


def summarize(folder, inputs, models, results):
    expected = {row["id"]: row["label"] for row in inputs}
    metrics = {}
    for model in models:
        found = {r["id"]: r for r in results if r["model"] == model}
        y = [expected[i] for i in expected if i in found]
        pred = [found[i].get("pred", "") for i in expected if i in found]
        valid = sum(p in taxonomy.CATEGORIES for p in pred)
        complete = len(found) == len(expected)
        accuracy = round(100 * accuracy_score(y, pred), 2) if y else None
        metrics[model] = {
            "total": len(expected), "completed": len(found), "valid": valid,
            "correct": sum(a == b for a, b in zip(y, pred)),
            "accuracy_pct": accuracy if complete else None,
            "partial_accuracy_pct": accuracy if not complete else None,
            "macro_f1": round(f1_score(
                y, pred, labels=taxonomy.CATEGORIES, average="macro", zero_division=0
            ), 4) if complete else None,
            "labels": taxonomy.CATEGORIES + [""],
            "confusion_matrix": confusion_matrix(
                y, pred, labels=taxonomy.CATEGORIES + [""]
            ).tolist() if y else None,
            "final": complete,
        }
    write_json(folder / "metrics.json", metrics)
    rows = []
    lookup = {(r["model"], r["id"]): r for r in results}
    for row in inputs:
        item = dict(row)
        for model in models:
            result = lookup.get((model, row["id"]), {})
            item[model] = result.get("pred", "")
            item[model + "_error"] = result.get("error", "")
        rows.append(item)
    write_text(folder / "comparison.csv", "\ufeff" + pd.DataFrame(rows).to_csv(index=False))
    return metrics


def audit(folder, inputs, prompt, spec):
    """Recompute from raw replies; never rewrite responses or human labels."""
    from collections import Counter

    results = load_results(folder)
    expected = {row["id"]: row for row in inputs}
    keys = [(row["model"], row["id"]) for row in results]
    if any(model not in spec["models"] or rid not in expected for model, rid in keys):
        raise ValueError("Unexpected model or test ID in results.")
    if any(row["label"] != expected[row["id"]]["label"] for row in results):
        raise ValueError("Response labels do not match frozen test labels.")
    report = {
        "prompt_hash_verified": digest(prompt) == spec["prompt_sha256"],
        "inputs_hash_verified": digest(json.dumps(
            inputs, ensure_ascii=False, sort_keys=True
        )) == spec["inputs_sha256"],
        "test_file": str(config.BASE_DIR / "data/ml/split/test.csv"),
        "api_base_url": spec["base_url"],
        "models": {}, "disagreements": [],
    }
    predictions, correct_ids = {}, {}
    for model in spec["models"]:
        rows = [row for row in results if row["model"] == model]
        preds = {}
        for row in rows:
            try:
                preds[row["id"]] = parse_category(row["raw"], strip_whitespace=True)
            except (ValueError, KeyError, TypeError):
                preds[row["id"]] = ""
        predictions[model] = preds
        correct_ids[model] = {rid for rid, pred in preds.items()
                              if pred == expected[rid]["label"]}
        reasoning = [((row.get("usage") or {}).get("completion_tokens_details")
                      or {}).get("reasoning_tokens", 0) or 0 for row in rows]
        report["models"][model] = {
            "completed": len(rows), "total": len(inputs),
            "returned_models": dict(Counter(row["returned_model"] for row in rows)),
            "strict_correct": sum(row["pred"] == row["label"] for row in rows),
            "whitespace_normalized_correct": len(correct_ids[model]),
            "whitespace_normalized_accuracy_pct": round(
                100 * len(correct_ids[model]) / len(inputs), 2
            ) if len(rows) == len(inputs) else None,
            "invalid_after_whitespace_normalization": sum(not p for p in preds.values()),
            "finish_reasons": dict(Counter(row["finish_reason"] for row in rows)),
            "reasoning_tokens_total": sum(reasoning),
            "reasoning_tokens_max": max(reasoning, default=0),
            "requests_with_reasoning_tokens": sum(n > 0 for n in reasoning),
        }
    for rid, row in expected.items():
        if any(predictions[m].get(rid, "") != row["label"] for m in spec["models"]):
            report["disagreements"].append({
                "id": rid, "human_label": row["label"], "input": row["input"],
                "predictions": {m: predictions[m].get(rid, "") for m in spec["models"]},
            })
    a, b = spec["models"]
    report["same_correct_ids"] = correct_ids[a] == correct_ids[b]
    report["both_disagree_with_reference"] = len(
        set(expected) - (correct_ids[a] | correct_ids[b])
    ) if all(len(predictions[m]) == len(inputs) for m in spec["models"]) else None
    write_json(folder / "audit.json", report)
    print(json.dumps({k: v for k, v in report.items() if k != "disagreements"},
                     ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs=2, default=["qwen/qwen3-32b", config.LLM_MODEL])
    parser.add_argument("--output", type=Path,
                        default=config.BASE_DIR / "output/prompt1_controlled")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--audit-only", action="store_true",
                        help="Verify experiment and rescore raw replies without API calls.")
    args = parser.parse_args()
    if len(set(args.models)) != 2:
        parser.error("Choose two different model IDs.")
    with experiment_lock(args.output):
        run(args)


def run(args):
    inputs, prompt, spec = prepare(args.output, args.models)
    print(f"Frozen {len(inputs)} test tweets; models: {args.models}", flush=True)
    if args.audit_only:
        audit(args.output, inputs, prompt, spec)
        return
    if args.prepare_only:
        print(f"Prepared: {args.output}")
        return
    results = load_results(args.output)
    done = {(r["model"], r["id"]) for r in results}
    pending = [(model, row) for row in inputs for model in args.models
               if (model, row["id"]) not in done]
    client = OpenAI(api_key=config.LLM_API_KEY, base_url=config.LLM_BASE_URL,
                    timeout=30, max_retries=0)
    try:
        # Start sequentially to detect connectivity/authentication problems before batching.
        while pending and len(results) < 2:
            model, row = pending.pop(0)
            save_response(args.output, results, classify(client, model, row, prompt, spec))
        for start in range(0, len(pending), 4):
            with ThreadPoolExecutor(max_workers=4) as pool:
                futures = [pool.submit(classify, client, model, row, prompt, spec)
                           for model, row in pending[start:start + 4]]
                # Persist successful requests even when another request fails.
                errors = []
                for future in futures:
                    try:
                        response = future.result()
                    except Exception as exc:
                        errors.append(exc)
                    else:
                        try:
                            save_response(args.output, results, response)
                        except Exception as exc:
                            errors.append(exc)
                if errors:
                    raise errors[0]
            print(f"Saved {len(results)}/{2 * len(inputs)}", flush=True)
    except Exception as exc:
        detail = f" File: {exc.filename}" if isinstance(exc, OSError) and exc.filename else ""
        print(f"Stopped ({type(exc).__name__}).{detail} Responses in the journal are preserved; rerun to resume.")
        raise SystemExit(1) from None
    finally:
        client.close()
        if results:
            metrics = summarize(args.output, inputs, args.models, results)
            print(json.dumps(metrics, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
