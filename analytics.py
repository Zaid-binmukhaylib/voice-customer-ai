import json

import pandas as pd

import config
from services import taxonomy

RESULTS_CSV = config.BASE_DIR / "output" / "results.csv"
SUMMARY_JSON = config.BASE_DIR / "output" / "summary.json"


def _dist(series):
    counts = series.value_counts()
    total = int(counts.sum())
    return [
        {"label": k, "count": int(v), "pct": round(100 * v / total, 1)}
        for k, v in counts.items()
    ]


def compute(df=None):
    if df is None:
        # keep_default_na: بدونها يحوّل pandas النص "N/A" إلى NaN فينكسر عدّ الإدارات
        df = pd.read_csv(RESULTS_CSV, keep_default_na=False)

    failed = df[df["error"].notna() & (df["error"] != "")]
    ok = df.drop(failed.index)

    not_complaints = ok[ok["complaint_type"] == taxonomy.NOT_A_COMPLAINT]
    complaints = ok.drop(not_complaints.index)
    with_dept = complaints[complaints["assigned_department"] != taxonomy.NOT_APPLICABLE]

    types = _dist(complaints["complaint_type"])
    entities = _dist(complaints["responsible_entity"])
    depts = _dist(with_dept["assigned_department"])

    authors = complaints["author_username"].nunique()
    repeated = int((complaints["author_username"].value_counts() > 1).sum())

    return {
        "total_rows_processed": int(len(df)),
        "failed_rows": int(len(failed)),
        "excluded_not_complaints": int(len(not_complaints)),
        "total_complaints": int(len(complaints)),
        "complaints_routed_to_departments": int(len(with_dept)),
        "complaint_type_distribution": types,
        "responsible_entity_distribution": entities,
        "department_distribution": depts,
        "top_complaint_type": types[0]["label"] if types else None,
        "top_entity": entities[0]["label"] if entities else None,
        "top_department": depts[0]["label"] if depts else None,
        "kpis": {
            "distinct_authors": int(authors),
            "repeat_complainers": repeated,
            "repeat_complainer_pct": round(100 * repeated / max(authors, 1), 1),
            "unclear_entity_pct": round(
                100 * (complaints["responsible_entity"] == "غير محدد").sum()
                / max(len(complaints), 1),
                1,
            ),
            "source_threads": int(complaints["conversation_id"].nunique()),
            "avg_complaints_per_author": round(len(complaints) / max(authors, 1), 2),
            "avg_complaints_per_thread": round(
                len(complaints) / max(complaints["conversation_id"].nunique(), 1), 1
            ),
        },
    }


def as_text(s):
    lines = [
        "ملخص إحصائي للشكاوى",
        "=" * 30,
        f"إجمالي الشكاوى: {s['total_complaints']}",
        f"إجمالي الردود المعالجة: {s['total_rows_processed']}",
        f"مستبعدة لأنها ليست شكوى: {s['excluded_not_complaints']}",
        f"فشل تصنيفها: {s['failed_rows']}",
        "",
    ]

    lines.append("توزيع أنواع الشكاوى:")
    for d in s["complaint_type_distribution"]:
        lines.append(f"- {d['label']}: {d['count']} ({d['pct']}%)")
    lines.append("")

    lines.append("توزيع الجهات المسؤولة:")
    for d in s["responsible_entity_distribution"]:
        lines.append(f"- {d['label']}: {d['count']} ({d['pct']}%)")
    lines.append("")

    lines.append(f"أكثر جهة مسؤولة: {s['top_entity']}")
    lines.append("")

    lines.append(
        f"توزيع الإدارات (شكاوى الصندوق فقط، {s['complaints_routed_to_departments']} شكوى):"
    )
    for d in s["department_distribution"]:
        lines.append(f"- {d['label']}: {d['count']} ({d['pct']}%)")
    lines.append("")

    k = s["kpis"]

    lines.append("مؤشرات:")
    lines.append(f"- عدد المشتكين المختلفين: {k['distinct_authors']}")
    lines.append(f"- نسبة المشتكين المتكررين: {k['repeat_complainer_pct']}%")
    lines.append(f"- نسبة الشكاوى غير محددة الجهة: {k['unclear_entity_pct']}%")
    lines.append(f"- متوسط الشكاوى لكل مستخدم: {k['avg_complaints_per_author']}")
    lines.append(f"- متوسط الشكاوى لكل تغريدة مصدر: {k['avg_complaints_per_thread']}")
    lines.append("")

    lines.append(f"أكثر نوع شكوى: {s['top_complaint_type']}")
    lines.append(f"أكثر إدارة أُسندت إليها الشكاوى: {s['top_department']}")

    return "\n".join(lines)


def run():
    s = compute()
    SUMMARY_JSON.parent.mkdir(exist_ok=True)
    SUMMARY_JSON.write_text(json.dumps(s, ensure_ascii=False, indent=2), encoding="utf-8")
    print(as_text(s))
    print()
    print(f" حُفِظ الملخص في {SUMMARY_JSON}")
    if s["failed_rows"]:
        print(f"  {s['failed_rows']} صف فشل تصنيفه ومُستبعد من الإحصاءات")
    return s


if __name__ == "__main__":
    run()
