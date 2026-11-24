import json
import re

import pandas as pd

import config
from services import taxonomy

RESULTS_CSV = config.BASE_DIR / "output" / "results.csv"
SUMMARY_JSON = config.BASE_DIR / "output" / "summary.json"


# Bank names as written in tweets, used to find which bank recurs in complaints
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


PING_PONG = "تبادل المسؤولية بين الجهات"
NO_REPLY = "عدم الرد أو ضعف المتابعة"
OTHER = "أخرى"
CONCENTRATION_MIN = 20  # Minimum complaints of a type before we treat it as concentrated in a few people
TOP_PEOPLE = 3  # How many complainers to show in the concentration pattern
RECENT_DAYS = 30  # "Recent" = the last 30 days before the newest complaint in the data
# Following up and communicating with beneficiaries belongs to this sector in the routing guide (Prompt 2)
REPEAT_OWNER = "قطاع تجربة المواطن"


def _people(n):
    # Arabic noun-number agreement: 3-10 plural, 11-99 singular accusative, otherwise singular genitive ("100 مشتكٍ")
    r = n % 100
    if 3 <= r <= 10:
        return f"{n} مشتكين"
    if r >= 11:
        return f"{n} مشتكيًا"
    return f"{n} مشتكٍ"


def _complaints(n):
    return f"{n} شكاوى" if 3 <= n % 100 <= 10 else f"{n} شكوى"


def _dates(complaints):
    # Older dates use the +00:00 format; newer ones from the X API use .000Z
    return pd.to_datetime(complaints["created_at"], format="ISO8601", utc=True)


MONTHS = ["يناير", "فبراير", "مارس", "أبريل", "مايو", "يونيو",
          "يوليو", "أغسطس", "سبتمبر", "أكتوبر", "نوفمبر", "ديسمبر"]


def _peak(dates):
    # Busiest two consecutive days in Riyadh time: complaints pile up on specific days
    # (e.g. Oct 25-26 had 40 support-delay complaints vs. 2-6 on the other days of the week)
    local = dates.dt.tz_convert("Asia/Riyadh").dt.floor("D")
    days = local.value_counts().sort_index()
    if days.empty:
        return 0, "", local.iloc[:0].index
    days = days.asfreq("D", fill_value=0)
    pairs = days + days.shift(-1, fill_value=0)
    d1 = pairs.idxmax()
    d2 = d1 + pd.Timedelta(days=1)
    if d1.month == d2.month:
        label = f"يومي {d1.day} و{d2.day} {MONTHS[d1.month - 1]}"
    else:
        label = f"يومي {d1.day} {MONTHS[d1.month - 1]} و{d2.day} {MONTHS[d2.month - 1]}"
    # The rows of those two days, to tell whether the peak comes from many posts or a single one
    return int(pairs.max()), label, local[(local == d1) | (local == d2)].index


def _patterns(complaints, with_dept, banks):
    # Each pattern is a standalone line with the comparison already computed, so Prompt 3 only
    # phrases it and never has to calculate or join numbers across lines. It also carries the data
    # its recommendation needs (owning department, volume, follow-up indicator); report.py attaches
    # that to the recommendation instead of having the model copy it
    types = complaints["complaint_type"].value_counts()
    people = complaints.groupby("complaint_type")["author_username"].nunique()
    pct = lambda n, total: round(100 * n / max(total, 1), 1)
    dates = _dates(complaints)
    since = dates.max() - pd.Timedelta(days=RECENT_DAYS)
    out = []

    def routed(rows):
        # The department these complaints were routed to most often (fund complaints only)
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
        peak, days, rows = _peak(recent)
        line += f"؛ وفي آخر {RECENT_DAYS} يومًا: {_complaints(len(recent))} منه"
        if peak:
            threads = complaints.loc[rows, "conversation_id"].value_counts()
            line += (
                f"، {peak} منها في {days}، في {len(threads)} من المنشورات المصدر، "
                f"وأكبر منشورين منها تحتهما {int(threads.head(2).sum())}"
            )
        pattern(
            line, dept, types[top],
            f"شكاوى {top} في أعلى يومين خلال آخر {RECENT_DAYS} يومًا: {peak}",
        )

    if banks:
        # Most common type among complaints that mention the bank, with its base, so a bank mention
        # is not written up as if it were part of a type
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
        # Every complaint after a person's first is what proper follow-up on the first would prevent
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

    # Types that already have their own line above are skipped here, so no insight repeats for the same type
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


def _coverage(df):
    # Collection from X is uneven across months; without this table Prompt 3 would read a volume change as a change in the problem
    month = _dates(df).dt.tz_convert("Asia/Riyadh").dt.strftime("%Y-%m")
    is_complaint = (df["category"] == taxonomy.COMPLAINT).to_numpy()
    months = pd.period_range(month.min(), month.max(), freq="M").strftime("%Y-%m")
    return [
        {
            "month": m,
            "replies": int((month == m).sum()),
            "complaints": int(((month == m).to_numpy() & is_complaint).sum()),
        }
        for m in months
    ]


def _type_details(complaints, with_dept, since):
    # Per-type details computed up front, so Prompt 3 can compare types and draw conclusions
    # without calculating. A type's share within each period (not its raw count) is what is
    # comparable, since collection volume varies between periods
    recent = (_dates(complaints) > since).to_numpy()
    n_recent, n_before = int(recent.sum()), int((~recent).sum())
    pct = lambda n, total: round(100 * n / max(total, 1), 1)
    out = []
    for t, n in complaints["complaint_type"].value_counts().items():
        is_t = (complaints["complaint_type"] == t).to_numpy()
        part = complaints[is_t]
        r = int((is_t & recent).sum())
        depts = with_dept.loc[with_dept.index.intersection(part.index), "assigned_department"].value_counts()
        out.append({
            "label": t,
            "count": int(n),
            "people": int(part["author_username"].nunique()),
            "top_people_complaints": int(part["author_username"].value_counts().head(TOP_PEOPLE).sum()),
            "threads": int(part["conversation_id"].nunique()),
            "before": int(n) - r,
            "before_pct": pct(int(n) - r, n_before),
            "recent": r,
            "recent_pct": pct(r, n_recent),
            "entities": [{"label": k, "count": int(v)} for k, v in part["responsible_entity"].value_counts().items()],
            "top_department": {"label": depts.index[0], "count": int(depts.iloc[0])} if len(depts) else None,
        })
    return {"since": f"{since:%Y-%m-%d}", "before_total": n_before, "recent_total": n_recent, "types": out}


def _top_threads(complaints, top=5):
    # Complaints are replies under posts; peak days may be replies to a single post rather than a general problem
    dates = _dates(complaints).dt.tz_convert("Asia/Riyadh")
    out = []
    for thread, part in complaints.groupby("conversation_id"):
        types = part["complaint_type"].value_counts()
        out.append({
            "count": int(len(part)),
            "people": int(part["author_username"].nunique()),
            "first_day": f"{dates[part.index].min():%Y-%m-%d}",
            "top_type": types.index[0],
            "top_type_count": int(types.iloc[0]),
        })
    return sorted(out, key=lambda d: -d["count"])[:top]


def _bank_mentions(complaints):
    text = complaints["clean_text"].astype(str)
    out = [{"label": bank, "count": int(text.str.contains(pattern).sum())} for bank, pattern in BANKS.items()]
    return sorted([d for d in out if d["count"]], key=lambda d: -d["count"])


# Text examples Prompt 3 reads to ground its actions; they never appear in the report, and numbers and evidence still come from the statistics
EXAMPLES_HEADER = "أمثلة من نصوص الشكاوى"
EXAMPLE_TYPES = 4  # Largest types only
EXAMPLES_PER_TYPE = 5
EXAMPLE_LENGTH = (60, 300)  # Shorter than this is unclear; longer bloats the summary


def _mask(text):
    # Long digit runs may be a phone, national ID or request number
    return re.sub(r"\d{7,}", "[رقم]", text)


def _examples(complaints):
    # Deterministic selection, no model: newest first, from different complainers and source posts
    # within the type, so a type's examples don't all come from one person or one thread
    dates = _dates(complaints)
    order = dates.sort_values(ascending=False, kind="stable").index
    out = []
    for complaint_type in complaints["complaint_type"].value_counts().index[:EXAMPLE_TYPES]:
        authors, threads, picked = set(), set(), 0
        for i in order:
            row = complaints.loc[i]
            if row["complaint_type"] != complaint_type:
                continue
            text = " ".join(str(row["clean_text"]).split())
            if not EXAMPLE_LENGTH[0] <= len(text) <= EXAMPLE_LENGTH[1]:
                continue
            if row["author_username"] in authors or row["conversation_id"] in threads:
                continue
            authors.add(row["author_username"])
            threads.add(row["conversation_id"])
            out.append({
                "id": f"م{len(out) + 1}",
                "complaint_type": complaint_type,
                "tweet_id": str(row["id"]),
                "created_at": f"{dates[i]:%Y-%m-%d}",
                "text": _mask(text),
            })
            picked += 1
            if picked == EXAMPLES_PER_TYPE:
                break
    return out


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
    since = _dates(complaints).max() - pd.Timedelta(days=RECENT_DAYS) if len(complaints) else None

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
        "coverage": _coverage(ok) if len(ok) else [],
        "type_details": _type_details(complaints, with_dept, since) if len(complaints) else None,
        "top_threads": _top_threads(complaints),
        "source_threads": int(complaints["conversation_id"].nunique()),
        "period": {
            "start": f"{_dates(complaints).min():%Y-%m-%d}" if len(complaints) else None,
            "end": f"{_dates(complaints).max():%Y-%m-%d}" if len(complaints) else None,
        },
        "examples": _examples(complaints) if len(complaints) else [],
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

    if s.get("coverage"):
        lines.append("تغطية البيانات (الردود المجلوبة في كل شهر؛ الجلب غير منتظم، فحجم الشهر لا يقيس حجم المشكلة):")
        for d in s["coverage"]:
            lines.append(f"- {d['month']}: الردود {d['replies']}، الشكاوى منها {d['complaints']}")
        lines.append("")

    if s.get("patterns"):
        lines.append("مقارنات محسوبة مسبقًا (كل سطر مستقل بأرقامه):")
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

    details = s.get("type_details")
    if details:
        since = details["since"]
        lines.append(
            f"تفاصيل كل نوع. الفترتان: قبل {since} ({_complaints(details['before_total'])})، "
            f"ومنذ {since} ({_complaints(details['recent_total'])}). النسبة بين القوسين حصة النوع من شكاوى الفترة نفسها:"
        )
        for d in details["types"]:
            entities = "، ".join(f"{e['label']} {e['count']}" for e in d["entities"])
            line = (
                f"- {d['label']}: {_complaints(d['count'])} من {_people(d['people'])}، في {d['threads']} من المنشورات المصدر؛ "
                f"أكثر {_people(TOP_PEOPLE)} وراء {d['top_people_complaints']} منها؛ "
                f"قبل {since}: {d['before']} ({d['before_pct']}%)، منذ {since}: {d['recent']} ({d['recent_pct']}%)؛ "
                f"الجهة: {entities}"
            )
            if d["top_department"]:
                line += f"؛ أكثر إدارة أُسند إليها: {d['top_department']['label']} {d['top_department']['count']}"
            lines.append(line)
        lines.append("")

    if s.get("top_threads"):
        lines.append(
            f"المنشورات المصدر: الشكاوى ردود على منشورات، وعددها {s['source_threads']}. أكبر المنشورات بعدد الشكاوى تحتها:"
        )
        for d in s["top_threads"]:
            lines.append(
                f"- {_complaints(d['count'])} من {_people(d['people'])}، أول رد {d['first_day']}، "
                f"أكثر نوع فيها: {d['top_type']} {d['top_type_count']}"
            )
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

    if s.get("examples"):
        lines.append("")
        lines.append(
            f"{EXAMPLES_HEADER} (مختارة آليًا من أكبر {EXAMPLE_TYPES} أنواع: الأحدث من مشتكين ومنشورات مختلفة في كل نوع. "
            "ليست عينة إحصائية: لا تُعدّ، ولا يُنقل منها رقم ولا دليل):"
        )
        current = None
        for e in s["examples"]:
            if e["complaint_type"] != current:
                current = e["complaint_type"]
                lines.append(f"{current}:")
            lines.append(f"- [{e['id']}] {e['text']}")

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
