import json
import re
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

import config
from services import taxonomy
from services.llm_service import ask

RESULTS_CSV = config.BASE_DIR / "output" / "results.csv"
MAX_WORKERS = 5
RETRIES = 3
BATCH = 25

FATAL = re.compile(
    r"insufficient|credit|quota|billing|payment_required|invalid_api_key|"
    r"authentication|unauthorized|402|401",
    re.IGNORECASE,
)


class OutOfCredit(Exception):
    pass

# Qwen3 يفهم /no_think ويجاوب مباشرة بدون خطوات تفكير، وبهالطريقة قسنا دقة برومت 1
NO_THINK = "\n\n/no_think"
P1 = (config.BASE_DIR / "prompts" / "prompt_1_classify.txt").read_text(encoding="utf-8") + NO_THINK
P2 = (config.BASE_DIR / "prompts" / "prompt_2_rootcause.txt").read_text(encoding="utf-8") + NO_THINK


def _parse(raw):
    return json.loads(raw[raw.find("{"): raw.rfind("}") + 1])


def _ask_json(system, user, *, temperature=0):
    for attempt in range(RETRIES):
        try:
            return _parse(ask(system, user, temperature=temperature))
        except Exception as exc:
            if "data_inspection_failed" in str(exc):
                raise RuntimeError("رفضه فلتر المحتوى") from exc
            if FATAL.search(str(exc)):
                raise OutOfCredit(str(exc)[:150]) from exc
            if attempt == RETRIES - 1:
                raise
    return None


def classify(tweet):
    data = _ask_json(P1, tweet, temperature=config.PROMPT1_TEMPERATURE)
    category = taxonomy.snap(data.get("category"), taxonomy.CATEGORIES, taxonomy.UNSPECIFIED)
    if category != taxonomy.COMPLAINT:
        return category, taxonomy.NOT_APPLICABLE, taxonomy.NOT_APPLICABLE
    return (
        category,
        taxonomy.snap(data.get("complaint_type"), taxonomy.COMPLAINT_TYPES, "أخرى"),
        taxonomy.snap(data.get("responsible_entity"), taxonomy.ENTITIES, "غير محدد"),
    )


def assign_department(tweet, complaint_type, entity):
    if entity != taxonomy.REDF:
        return taxonomy.NOT_APPLICABLE

    user = (
        f"Complaint:\n{tweet}\n\n"
        f"complaint_type: {complaint_type}\n"
        f"responsible_entity: {entity}"
    )
    value = _ask_json(P2, user).get("assigned_department", "")
    if value == taxonomy.NOT_APPLICABLE:
        return value
    return taxonomy.snap(value, taxonomy.DEPARTMENTS, "أخرى")


def process(row):
    tweet = row["clean_text"]
    out = {
        "id": row["id"],
        "created_at": row["created_at"],
        "author_username": row["author_username"],
        "text": row["text"],
        "clean_text": tweet,
        "conversation_id": row["conversation_id"],
        "category": "",
        "complaint_type": "",
        "responsible_entity": "",
        "assigned_department": "",
        "error": "",
    }
    try:
        category, complaint_type, entity = classify(tweet)
        out["category"] = category
        out["complaint_type"] = complaint_type
        out["responsible_entity"] = entity
        out["assigned_department"] = assign_department(tweet, complaint_type, entity)
    except OutOfCredit:
        raise
    except Exception as exc:
        out["error"] = str(exc)[:120]
    return out


def _load_done():
    if not RESULTS_CSV.exists():
        return {}
    try:
        prev = pd.read_csv(RESULTS_CSV, keep_default_na=False, dtype={"id": str})
    except Exception:
        return {}
    if "error" not in prev.columns:
        return {}
    ok = prev[prev["error"] == ""]
    return {r["id"]: r.to_dict() for _, r in ok.iterrows()}


def _save(rows):
    pd.DataFrame(rows).to_csv(RESULTS_CSV, index=False, encoding="utf-8-sig")


def run(limit=None, resume=True):
    RESULTS_CSV.parent.mkdir(exist_ok=True)

    df = pd.read_csv(config.TWEETS_CSV, dtype={"id": str, "conversation_id": str})
    if limit:
        df = df.head(limit)

    ids = set(df["id"])
    done = {k: v for k, v in _load_done().items() if k in ids} if resume else {}
    todo = [r for _, r in df.iterrows() if r["id"] not in done]

    print(f"إجمالي الشكاوى : {len(df)}")
    if done:
        print(f"مصنّف مسبقًا   : {len(done)}  (يُتخطى)")
    print(f"سيُصنَّف الآن    : {len(todo)} بـ {MAX_WORKERS} خيوط متوازية")

    if not todo:
        print("لا جديد. النتائج الحالية كاملة.")
        return pd.DataFrame(done.values())

    results = list(done.values())
    stopped = None

    for start in range(0, len(todo), BATCH):
        chunk = todo[start : start + BATCH]
        try:
            with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
                results.extend(pool.map(process, chunk))
        except OutOfCredit as exc:
            stopped = str(exc)
            break
        finally:
            _save(results)
        print(f"   حُفِظت {len(results)} من {len(df)}")

    out = pd.DataFrame(results)
    failed = int((out["error"] != "").sum()) if len(out) else 0

    print()
    print(f"حُفِظت {len(out)} نتيجة في {RESULTS_CSV}")
    print(f"   نجحت : {len(out) - failed}")
    print(f"   فشلت : {failed}")
    for value, fixed in taxonomy.snaps():
        print(f"   صُحّح: {value!r} إلى {fixed!r}")

    if stopped:
        print()
        print("توقف التشغيل: نفد الرصيد أو فشلت المصادقة.")
        print(f"   {stopped}")
        print(f"   المصنَّف محفوظ ({len(out)} صف). اشحن الرصيد ثم أعد التشغيل — يكمل من حيث توقف.")
        raise SystemExit(2)

    return out


if __name__ == "__main__":
    run()
    import analytics
    import report

    analytics.run()
    report.run()
