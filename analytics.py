import json

import pandas as pd

import config
from services import taxonomy
from services.ml_classifier import REVISION

RESULTS_CSV = config.BASE_DIR / "output" / "results.csv"
SUMMARY_JSON = config.BASE_DIR / "output" / "summary.json"
ML_CSV = config.BASE_DIR / "output" / "ml_predictions.csv"


# البنوك كما تُكتب في التغريدات، عشان نعرف أي بنك يتكرر في الشكاوى
BANKS = {
    "مصرف الراجحي": "الراجحي",
    "البنك الأهلي": "الاهلي|الأهلي",
    "مصرف الإنماء": "الانماء|الإنماء",
    "بنك البلاد": "بنك.?البلاد",
    "بنك الرياض": "بنك.?الرياض",
    "بنك الجزيرة": "بنك.?الجزيرة",
    "البنك العربي": "العربي(?!ة)",
}


def _dist(series):
    counts = series.value_counts()
    total = int(counts.sum())
    return [
        {"label": k, "count": int(v), "pct": round(100 * v / total, 1)}
        for k, v in counts.items()
    ]


def _authors_by_type(complaints):
    g = complaints.groupby("complaint_type")["author_username"]
    return [
        {"label": k, "count": int(n), "authors": int(a)}
        for k, n, a in zip(g.size().index, g.size(), g.nunique())
    ]


def _types_by_entity(complaints, top=3):
    out = []
    for entity, part in complaints.groupby("responsible_entity"):
        counts = part["complaint_type"].value_counts().head(top)
        out.append({
            "label": entity,
            "count": int(len(part)),
            "top_types": [{"label": k, "count": int(v)} for k, v in counts.items()],
        })
    return sorted(out, key=lambda d: -d["count"])


def _ml_categories(ok, category):
    if not ML_CSV.exists():
        return None
    ml = pd.read_csv(ML_CSV, dtype=str, keep_default_na=False)
    if "encoder_revision" not in ml.columns:
        return None
    ml = ml[(ml["split"] == "test") & (ml["encoder_revision"] == REVISION)].set_index("id")
    ids = ok["id"].astype(str)
    found = ids.isin(ml.index).to_numpy()
    if not found.any():
        return None

    llm = category[found].to_numpy()
    rows = ml.loc[ids[found]]
    pred = rows["ml"].to_numpy()
    human = rows["label"].to_numpy()
    total = int(found.sum())
    pct = lambda n: round(100 * n / total, 1)
    dist = lambda labels: [
        {"label": c, "count": int((labels == c).sum()), "pct": pct((labels == c).sum())}
        for c in taxonomy.CATEGORIES
    ]
    return {
        "total": total,
        "distribution": dist(pred),
        "llm_distribution": dist(llm),
        "encoder_revision": REVISION,
        "agreement_pct": pct((pred == llm).sum()),
        "ml_accuracy_pct": pct((pred == human).sum()),
        "llm_accuracy_pct": pct((llm == human).sum()),
    }


PING_PONG = "تبادل المسؤولية بين الجهات"
NO_REPLY = "عدم الرد أو ضعف المتابعة"
OTHER = "أخرى"
CONCENTRATION_MIN = 20  # أقل عدد شكاوى لنوع حتى نعدّ تركّزه على أشخاص قليلين
TOP_PEOPLE = 3  # كم مشتكٍ نعرض في نمط التركّز
RECENT_DAYS = 30  # "الأحدث" = آخر 30 يومًا قبل أحدث شكوى في البيانات
# متابعة المستفيد والتواصل معه من اختصاص هذا القطاع في دليل التوجيه (برومت 2)
REPEAT_OWNER = "قطاع تجربة المواطن"


def _people(n):
    # تمييز العدد: 3-10 جمع، 11-99 مفرد منصوب، والباقي مفرد مجرور ("100 مشتكٍ")
    r = n % 100
    if 3 <= r <= 10:
        return f"{n} مشتكين"
    if r >= 11:
        return f"{n} مشتكيًا"
    return f"{n} مشتكٍ"


def _complaints(n):
    return f"{n} شكاوى" if 3 <= n % 100 <= 10 else f"{n} شكوى"


def _dates(complaints):
    # التواريخ القديمة بصيغة +00:00 والجديدة من X API بصيغة .000Z
    return pd.to_datetime(complaints["created_at"], format="ISO8601", utc=True)


MONTHS = ["يناير", "فبراير", "مارس", "أبريل", "مايو", "يونيو",
          "يوليو", "أغسطس", "سبتمبر", "أكتوبر", "نوفمبر", "ديسمبر"]


def _peak(dates):
    # أعلى يومين متتاليين بتوقيت الرياض: الشكاوى تتكدّس في أيام بعينها (يوما 25 و26 أكتوبر
    # فيهما 40 شكوى تأخر دعم مقابل 2-6 في باقي أيام الأسبوع)
    days = dates.dt.tz_convert("Asia/Riyadh").dt.floor("D").value_counts().sort_index()
    if days.empty:
        return 0, ""
    days = days.asfreq("D", fill_value=0)
    pairs = days + days.shift(-1, fill_value=0)
    d1 = pairs.idxmax()
    d2 = d1 + pd.Timedelta(days=1)
    if d1.month == d2.month:
        label = f"يومي {d1.day} و{d2.day} {MONTHS[d1.month - 1]}"
    else:
        label = f"يومي {d1.day} {MONTHS[d1.month - 1]} و{d2.day} {MONTHS[d2.month - 1]}"
    return int(pairs.max()), label


def _patterns(complaints, with_dept, banks):
    # كل نمط سطر مستقل فيه المقارنة محسوبة جاهزة، عشان برومت 3 يصيغها بس وما يحتاج
    # يحسب أو يربط أرقام من سطور مختلفة. ومعه ما تحتاجه توصيته من البيانات (الإدارة
    # المالكة والحجم ومؤشر المتابعة)، يُلحقه report.py بالتوصية بدل ما ينسخه الموديل
    types = complaints["complaint_type"].value_counts()
    people = complaints.groupby("complaint_type")["author_username"].nunique()
    pct = lambda n, total: round(100 * n / max(total, 1), 1)
    dates = _dates(complaints)
    since = dates.max() - pd.Timedelta(days=RECENT_DAYS)
    out = []

    def routed(rows):
        # أكثر إدارة أُسندت إليها هذه الشكاوى (شكاوى الصندوق منها فقط)
        d = with_dept.loc[with_dept.index.intersection(rows.index), "assigned_department"].value_counts()
        return (d.index[0], int(d.iloc[0])) if len(d) else ("", 0)

    def pattern(line, department, scale, indicator, partner=""):
        out.append({
            "line": line,
            "department": department,
            "partner": partner,
            "scale": int(scale),
            "indicator": indicator,
        })

    if len(types):
        top = types.index[0]
        is_top = complaints["complaint_type"] == top
        dept, n = routed(complaints[is_top])
        line = (
            f"أكبر نوع: {top}، {_complaints(types[top])} ({pct(types[top], len(complaints))}% "
            f"من إجمالي الشكاوى) من {_people(people[top])}"
        )
        if dept:
            line += f"، أُسند منها {n} إلى {dept}"
        recent = dates[is_top & (dates > since)]
        peak, days = _peak(recent)
        line += f"؛ وفي آخر {RECENT_DAYS} يومًا: {_complaints(len(recent))} منه"
        if peak:
            line += f"، {peak} منها في {days}"
        pattern(
            line, dept, types[top],
            f"شكاوى {top} في أعلى يومين خلال آخر {RECENT_DAYS} يومًا: {peak}",
        )

    if banks:
        # النوع الأكثر في الشكاوى اللي تذكر البنك، مع أصله، عشان ما يُكتب ذكر البنك كأنه جزء من نوع
        bank = banks[0]["label"]
        named = complaints[complaints["clean_text"].astype(str).str.contains(BANKS[bank])]
        inside = named["complaint_type"].value_counts()
        t = inside.index[0]
        line = f"البنك الأبرز: {bank}، يُذكر بالاسم في {_complaints(len(named))}"
        if len(banks) > 1:
            line += f"، مقابل {banks[1]['count']} للبنك التالي ({banks[1]['label']})"
        line += f"؛ وأكثر نوع في الشكاوى التي تذكره: {t}، {inside.iloc[0]} من أصل {types[t]}"
        pattern(
            line, routed(named)[0], len(named),
            f"شكاوى {t} التي تذكر {bank}: {inside.iloc[0]} من أصل {types[t]}",
            partner=bank,
        )

    counts = complaints["author_username"].value_counts()
    repeat = counts[counts > 1]
    if len(repeat):
        # ما بعد الشكوى الأولى لكل شخص هو اللي تمنعه متابعته من شكواه الثانية
        later = int(repeat.sum() - len(repeat))
        later_share = f"{pct(later, len(complaints))}% من إجمالي الشكاوى"
        pattern(
            f"التكرار: {_people(len(repeat))} من أصل {len(counts)} ({pct(len(repeat), len(counts))}% "
            f"من المشتكين) رفعوا أكثر من شكوى، وهم وراء {_complaints(int(repeat.sum()))} "
            f"({pct(repeat.sum(), len(complaints))}% من إجمالي الشكاوى)، "
            f"منها {_complaints(later)} بعد الشكوى الأولى لكل منهم ({later_share})",
            REPEAT_OWNER, later,
            f"شكاوى المشتكين بعد شكواهم الأولى: {later} ({later_share})",
        )

    if NO_REPLY in types:
        rows = complaints[complaints["complaint_type"] == NO_REPLY]
        authors = rows["author_username"].unique()
        other = complaints[complaints["author_username"].isin(authors) & (complaints["complaint_type"] != NO_REPLY)]
        line = f"عدم الرد: {_complaints(types[NO_REPLY])} {NO_REPLY} من {_people(len(authors))}"
        if len(other):
            line += (
                f"، {other['author_username'].nunique()} منهم لهم أيضًا شكوى من نوع آخر "
                f"(أكثرها {other['complaint_type'].value_counts().index[0]})"
            )
        pattern(line, routed(rows)[0], types[NO_REPLY], f"شكاوى {NO_REPLY}: {types[NO_REPLY]}")

    # الأنواع اللي لها سطر خاص بها فوق ما ندخلها هنا، عشان ما تتكرر رؤية على نفس النوع
    used = {types.index[0], PING_PONG, NO_REPLY, OTHER} if len(types) else set()
    ratio = (types / people)[(types >= CONCENTRATION_MIN) & ~types.index.isin(used)]
    if len(ratio):
        t = ratio.idxmax()
        part = complaints[complaints["complaint_type"] == t]
        recent = int((dates[part.index] > since).sum())
        top_people = int(part["author_username"].value_counts().head(TOP_PEOPLE).sum())
        pattern(
            f"تركّز على أشخاص قليلين: {t}، {_complaints(types[t])} من {_people(people[t])} فقط، "
            f"أكثر {_people(TOP_PEOPLE)} منهم وراء {top_people} منها، و{recent} منها فقط "
            f"في آخر {RECENT_DAYS} يومًا (منذ {since:%Y-%m-%d})",
            routed(part)[0], types[t],
            f"شكاوى {t} في آخر {RECENT_DAYS} يومًا: {recent}",
        )
    return out


def _bank_mentions(complaints):
    text = complaints["clean_text"].astype(str)
    out = [{"label": bank, "count": int(text.str.contains(pattern).sum())} for bank, pattern in BANKS.items()]
    return sorted([d for d in out if d["count"]], key=lambda d: -d["count"])


def compute(df=None):
    if df is None:
        df = pd.read_csv(RESULTS_CSV, keep_default_na=False)

    failed = df[df["error"].notna() & (df["error"] != "")]
    ok = df.drop(failed.index)

    category = ok["category"]
    inquiries = ok[category == taxonomy.INQUIRY]
    unspecified = ok[category == taxonomy.UNSPECIFIED]
    complaints = ok[category == taxonomy.COMPLAINT]
    with_dept = complaints[complaints["assigned_department"] != taxonomy.NOT_APPLICABLE]

    types = _dist(complaints["complaint_type"])
    entities = _dist(complaints["responsible_entity"])
    depts = _dist(with_dept["assigned_department"])

    authors = complaints["author_username"].nunique()
    repeated = int((complaints["author_username"].value_counts() > 1).sum())
    banks = _bank_mentions(complaints)

    return {
        "total_rows_processed": int(len(df)),
        "failed_rows": int(len(failed)),
        "excluded_not_complaints": int(len(inquiries) + len(unspecified)),
        "excluded_inquiries": int(len(inquiries)),
        "excluded_unspecified": int(len(unspecified)),
        "total_complaints": int(len(complaints)),
        "complaints_routed_to_departments": int(len(with_dept)),
        "complaint_type_distribution": types,
        "responsible_entity_distribution": entities,
        "department_distribution": depts,
        "top_complaint_type": types[0]["label"] if types else None,
        "top_entity": entities[0]["label"] if entities else None,
        "top_department": depts[0]["label"] if depts else None,
        "authors_by_type": _authors_by_type(complaints),
        "types_by_entity": _types_by_entity(complaints),
        "bank_mentions": banks,
        "patterns": _patterns(complaints, with_dept, banks),
        "period": {
            "start": f"{_dates(complaints).min():%Y-%m-%d}" if len(complaints) else None,
            "end": f"{_dates(complaints).max():%Y-%m-%d}" if len(complaints) else None,
        },
        "ml_categories": _ml_categories(ok, category),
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
        f"مستبعدة لأنها استفسار: {s['excluded_inquiries']}",
        f"مستبعدة لأنها غير محددة (ليست شكوى ولا استفسار): {s['excluded_unspecified']}",
        f"فشل تصنيفها: {s['failed_rows']}",
    ]
    if s.get("period", {}).get("start"):
        lines.append(f"فترة الشكاوى: من {s['period']['start']} إلى {s['period']['end']}")
    lines.append("")

    if s.get("patterns"):
        lines.append("الأنماط الرئيسية (كل سطر مستقل بأرقامه):")
        for i, p in enumerate(s["patterns"], 1):
            lines.append(f"{i}. {p['line']}")
        lines.append("")

    authors = {d["label"]: d["authors"] for d in s.get("authors_by_type", [])}
    lines.append("توزيع أنواع الشكاوى (مع عدد المشتكين المختلفين في كل نوع):")
    for d in s["complaint_type_distribution"]:
        line = f"- {d['label']}: {d['count']} ({d['pct']}%)"
        if d["label"] in authors:
            line += f" من {_people(authors[d['label']])}"
        lines.append(line)
    lines.append("")

    lines.append("توزيع الجهات المسؤولة:")
    for d in s["responsible_entity_distribution"]:
        lines.append(f"- {d['label']}: {d['count']} ({d['pct']}%)")
    lines.append("")

    if s.get("types_by_entity"):
        lines.append("أكثر أنواع الشكاوى داخل كل جهة مسؤولة:")
        for d in s["types_by_entity"]:
            top = "، ".join(f"{t['label']} {t['count']}" for t in d["top_types"])
            lines.append(f"- {d['label']} ({d['count']}): {top}")
        lines.append("")

    if s.get("bank_mentions"):
        lines.append("الشكاوى التي يُذكر فيها بنك بالاسم:")
        for d in s["bank_mentions"]:
            lines.append(f"- {d['label']}: {d['count']}")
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
    lines.append(
        f"- المشتكون المتكررون (أكثر من شكوى): {_people(k['repeat_complainers'])}"
        f" ({k['repeat_complainer_pct']}% من المشتكين)"
    )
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
