import html
import csv
import hashlib
import json
import time
from datetime import datetime

import streamlit as st

import config
from services import ml_classifier, taxonomy

st.set_page_config(
    page_title="صوت العميل — صندوق التنمية العقارية",
    page_icon="🏠",
    layout="wide",
)

RESULTS_CSV = config.BASE_DIR / "output" / "results.csv"
SUMMARY_JSON = config.BASE_DIR / "output" / "summary.json"
REPORT_JSON = config.BASE_DIR / "output" / "executive_report.json"
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans+Arabic:wght@400;500;600;700&display=swap');

:root {
    --redf-green:      #1b8354;
    --redf-green-dark: #14663f;
    --redf-tint:       #f3fcf6;
    --ink:             rgba(0,0,0,0.88);
    --ink-secondary:   #6c737f;
    --ink-muted:       #9ca3af;
    --surface:         #ffffff;
    --page:            #f9fafb;
    --border:          #e5e7eb;
    --radius:          16px;
    --shadow:          0 2px 4px rgba(0,0,0,0.075);
}
html, body, .stApp, .stApp *,
.stApp h1, .stApp h2, .stApp h3, .stApp p, .stApp div,
.stApp span, .stApp button, .stApp textarea, .stApp label {
    font-family: 'IBM Plex Sans Arabic', system-ui, sans-serif !important;
}
.stApp { background: var(--page); direction: rtl; }
.stApp * { direction: rtl; text-align: right; }
.stApp textarea { direction: rtl; text-align: right; }
.redf-header {
    background: var(--redf-green);
    border-radius: var(--radius);
    padding: 22px 28px;
    margin-bottom: 22px;
}
.redf-header h1 {
    color: #fff !important;
    font-size: 26px !important;
    font-weight: 700 !important;
    margin: 0 0 4px 0 !important;
    padding: 0 !important;
}
.redf-header p {
    color: rgba(255,255,255,0.82) !important;
    font-size: 14px !important;
    margin: 0 !important;
}
.stTabs [role="tablist"] {
    gap: 6px;
    background: transparent;
    border-bottom: 1px solid var(--border);
}
.stTabs [role="tab"] {
    font-size: 15px !important;
    font-weight: 500 !important;
    color: var(--ink-secondary) !important;
    padding: 10px 22px;
}
.stTabs [role="tab"]:hover { color: var(--ink) !important; }
.stTabs [role="tab"][aria-selected="true"] {
    color: var(--redf-green) !important;
    border-bottom: 2px solid var(--redf-green) !important;
}
.stButton > button {
    border-radius: 8px;
    border: 1px solid var(--border);
    background: var(--surface);
    color: var(--ink);
    font-weight: 500;
    font-size: 14px;
    padding: 9px 16px;
    transition: all .15s;
}
.stButton > button:hover {
    border-color: var(--redf-green);
    color: var(--redf-green);
}
.stButton > button[kind="primary"] {
    background: var(--redf-green);
    border-color: var(--redf-green);
    color: #fff;
}
.stButton > button[kind="primary"]:hover {
    background: var(--redf-green-dark);
    border-color: var(--redf-green-dark);
    color: #fff;
}

.stTextArea textarea {
    border-radius: 12px !important;
    border: 1px solid var(--border) !important;
    font-size: 15px !important;
}
.stTextArea textarea:focus {
    border-color: var(--redf-green) !important;
    box-shadow: 0 0 0 3px rgba(27,131,84,0.10) !important;
}
.card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    box-shadow: var(--shadow);
    padding: 18px 20px;
    height: 100%;
}
.card-label { font-size: 13px; color: var(--ink-secondary); margin-bottom: 6px; font-weight: 500; }
.card-value { font-size: 30px; font-weight: 700; color: var(--ink); line-height: 1.1; }
.card-sub   { font-size: 12px; color: var(--ink-muted); margin-top: 6px; }

.section {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    box-shadow: var(--shadow);
    padding: 20px 22px;
    margin-bottom: 18px;
}
.section-title {
    font-size: 17px;
    font-weight: 700;
    color: var(--ink);
    margin: 0 0 4px 0;
}
.section-note { font-size: 12px; color: var(--ink-muted); margin: 0 0 14px 0; }
.viz-row { display: flex; align-items: center; gap: 12px; margin-bottom: 9px; }
.viz-label {
    flex: 0 0 200px;
    font-size: 13px;
    color: var(--ink);
    text-align: left;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}
.viz-track { flex: 1 1 auto; border-right: 1px solid var(--border); padding: 2px 0; }
.viz-bar {
    height: 18px;
    background: var(--redf-green);
    border-radius: 4px 0 0 4px;
    min-width: 2px;
}
.viz-value {
    flex: 0 0 84px;
    font-size: 12.5px;
    color: var(--ink-secondary);
    font-variant-numeric: tabular-nums;
    text-align: left;
    font-weight: 500;
}
.viz-base { font-size: 11.5px; color: var(--ink-muted); margin-top: 12px; }
.num-table { margin-bottom: 18px; }
.num-table table { width: 100%; border-collapse: collapse; font-size: 13px; }
.num-table th, .num-table td {
    padding: 7px 10px;
    text-align: right;
    border-bottom: 1px solid var(--border);
}
.num-table th { color: var(--ink-muted); font-weight: 600; font-size: 12px; }
.num-table td:not(:first-child) { width: 90px; color: var(--ink-muted); }
.res {
    background: var(--redf-tint);
    border: 1px solid rgba(27,131,84,0.18);
    border-radius: 12px;
    padding: 14px 16px;
}
.res-key { font-size: 12px; color: var(--ink-secondary); margin-bottom: 5px; }
.res-val { font-size: 16px; font-weight: 600; color: var(--redf-green); }
.res-skip { font-size: 11.5px; color: var(--ink-muted); margin-top: 6px; line-height: 1.4; }
.rec {
    background: var(--surface);
    border: 1px solid var(--border);
    border-right: 3px solid var(--redf-green);
    border-radius: 10px;
    padding: 14px 16px;
    margin-bottom: 10px;
}
.rec-dept {
    font-size: 13px;
    font-weight: 700;
    color: var(--redf-green);
    margin-bottom: 6px;
    display: flex;
    justify-content: space-between;
    align-items: center;
}
.rec-scale {
    background: var(--redf-tint);
    color: var(--redf-green);
    border-radius: 20px;
    padding: 2px 10px;
    font-size: 11.5px;
    font-weight: 600;
    font-variant-numeric: tabular-nums;
}
.rec-action { font-size: 14px; color: var(--ink); margin-bottom: 6px; line-height: 1.6; }
.rec-why { font-size: 12px; color: var(--ink-muted); line-height: 1.5; }

.insight {
    display: flex;
    gap: 10px;
    padding: 11px 0;
    border-bottom: 1px solid var(--border);
    font-size: 14px;
    color: var(--ink);
    line-height: 1.75;
}
.insight:last-child { border-bottom: none; }
.insight-num {
    flex: 0 0 24px;
    height: 24px;
    background: var(--redf-tint);
    color: var(--redf-green);
    border-radius: 50%;
    font-size: 12px;
    font-weight: 700;
    display: flex;
    align-items: center;
    justify-content: center;
}

.meta { font-size: 12.5px; color: var(--ink-muted); }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


def bars(dist):
    if not dist:
        return "<p class='meta'>لا توجد بيانات</p>"
    top = max(d["count"] for d in dist)
    rows = []
    for d in dist:
        w = 100 * d["count"] / top
        rows.append(
            f"<div class='viz-row'>"
            f"<div class='viz-label' title='{html.escape(d['label'])}'>{html.escape(d['label'])}</div>"
            f"<div class='viz-track'><div class='viz-bar' style='width:{w:.1f}%'></div></div>"
            f"<div class='viz-value'>{d['count']} · {d['pct']}%</div>"
            f"</div>"
        )
    return "".join(rows)


def chart(title, note, dist, base):
    return (
        f"<div class='section'>"
        f"<div class='section-title'>{html.escape(title)}</div>"
        f"<div class='section-note'>{html.escape(note)}</div>"
        f"{bars(dist)}"
        f"<div class='viz-base'>الأساس: {html.escape(base)}</div>"
        f"</div>"
    )


def table(title, dist):
    rows = "".join(
        f"<tr><td>{html.escape(x['label'])}</td>"
        f"<td>{x['count']}</td><td>{x['pct']}%</td></tr>"
        for x in dist
    )
    return (
        f"<div class='num-table'><div class='section-note'>{html.escape(title)}</div>"
        f"<table><thead><tr><th>البند</th><th>العدد</th><th>النسبة</th></tr></thead>"
        f"<tbody>{rows}</tbody></table></div>"
    )


def card(label, value, sub=""):
    sub_html = f"<div class='card-sub'>{html.escape(sub)}</div>" if sub else ""
    return (
        f"<div class='card'>"
        f"<div class='card-label'>{html.escape(label)}</div>"
        f"<div class='card-value'>{html.escape(str(value))}</div>"
        f"{sub_html}</div>"
    )


def rec_card(i, rec):
    # الإدارة المالكة والشريك والحجم والمؤشر من البيانات (analytics)، والإجراء والمبرر من برومت 3
    owner = html.escape(rec.get("department", ""))
    if rec.get("partner"):
        owner += f" · مع {html.escape(rec['partner'])}"
    indicator = (
        f"<div class='rec-why'>مؤشر المتابعة: {html.escape(rec['indicator'])}</div>"
        if rec.get("indicator") else ""
    )
    return (
        f"<div class='rec'>"
        f"<div class='rec-dept'><span>{i}. {owner}</span>"
        f"<span class='rec-scale'>{rec.get('scale', '؟')} شكوى</span></div>"
        f"<div class='rec-action'>{html.escape(rec.get('action', ''))}</div>"
        f"<div class='rec-why'>المبرر: {html.escape(rec.get('rationale', ''))}</div>"
        f"{indicator}</div>"
    )


def categories(s):
    total = s["total_rows_processed"] - s["failed_rows"]
    if "excluded_inquiries" in s:
        counts = [
            (taxonomy.COMPLAINT, s["total_complaints"]),
            (taxonomy.INQUIRY, s["excluded_inquiries"]),
            (taxonomy.UNSPECIFIED, s["excluded_unspecified"]),
        ]
    else:
        counts = [
            (taxonomy.COMPLAINT, s["total_complaints"]),
            ("ليست شكوى", s["excluded_not_complaints"]),
        ]
    return total, [
        {"label": label, "count": n, "pct": round(100 * n / max(total, 1), 1)}
        for label, n in counts
    ]


def freshness():
    if not RESULTS_CSV.exists():
        return None
    at = RESULTS_CSV.stat().st_mtime
    return at


st.markdown(
    "<div class='redf-header'>"
    "<h1>صوت العميل</h1>"
    "<p>تحليل شكاوى المستفيدين — صندوق التنمية العقارية</p>"
    "</div>",
    unsafe_allow_html=True,
)

tab_try, tab_analysis = st.tabs(["تجربة شكوى", "التحليل والرؤى"])


with tab_try:
    text = st.text_area("نص الشكوى", height=150, placeholder="الصق نص الشكوى هنا...")

    c_run, _ = st.columns([1, 4])
    with c_run:
        run = st.button("صنّف الشكوى", type="primary", width="stretch")

    if run:
        if not text.strip():
            st.warning("الصق نص الشكوى أولًا.")
        else:
            from pipeline import assign_department, classify
            from services.preprocessing import clean_text

            cleaned = clean_text(text)
            snaps_before = len(taxonomy.snaps())

            try:
                with st.spinner("جارٍ التصنيف والتوجيه..."):
                    category, complaint_type, entity = classify(cleaned)

                    skip = None
                    if category != taxonomy.COMPLAINT:
                        skip = f"التصنيف ({category}) ليس شكوى، فلا يُسنَد لإدارة"
                    elif entity != taxonomy.REDF:
                        skip = f"الجهة المسؤولة ({entity}) ليست الصندوق"

                    department = assign_department(cleaned, complaint_type, entity)

                st.markdown(
                    f"<div class='section'>"
                    f"<div class='section-title'>النص بعد التنظيف</div>"
                    f"<div class='section-note'>أُزيلت الروابط والمنشنات قبل الإرسال</div>"
                    f"<p style='font-size:14px;line-height:1.8;color:var(--ink)'>{html.escape(cleaned)}</p>"
                    f"</div>",
                    unsafe_allow_html=True,
                )

                r1, r2, r3 = st.columns(3)
                with r1:
                    st.markdown(
                        f"<div class='res'><div class='res-key'>التصنيف ونوع الشكوى — Prompt 1</div>"
                        f"<div class='res-val'>{html.escape(category)}"
                        + (
                            f" — {html.escape(complaint_type)}"
                            if category == taxonomy.COMPLAINT
                            else ""
                        )
                        + "</div></div>",
                        unsafe_allow_html=True,
                    )
                with r2:
                    st.markdown(
                        f"<div class='res'><div class='res-key'>الجهة المسؤولة — Prompt 1</div>"
                        f"<div class='res-val'>{html.escape(entity)}</div></div>",
                        unsafe_allow_html=True,
                    )
                with r3:
                    note = (
                        f"<div class='res-skip'>تُخطّي Prompt 2: {html.escape(skip)}</div>"
                        if skip
                        else ""
                    )
                    st.markdown(
                        f"<div class='res'><div class='res-key'>الإدارة — Prompt 2</div>"
                        f"<div class='res-val'>{html.escape(department)}</div>{note}</div>",
                        unsafe_allow_html=True,
                    )

                for value, fixed in taxonomy.snaps()[snaps_before:]:
                    st.warning(f"صُحّحت قيمة خارج القائمة: {value!r} إلى {fixed!r}")

            except Exception as exc:
                if "فلتر المحتوى" in str(exc):
                    st.error("رفضه فلتر المحتوى في الموديل — الشكوى لم تُصنَّف.")
                else:
                    st.error(f"فشل التصنيف: {exc}")


with tab_analysis:
    fresh = freshness()
    if fresh is not None and (
        not SUMMARY_JSON.exists() or SUMMARY_JSON.stat().st_mtime < fresh
    ):
        import analytics

        analytics.run()
    if fresh is None:
        st.info("لا توجد نتائج بعد. شغّل التصنيف الكامل أولًا.")
    else:
        at = fresh
        when = datetime.fromtimestamp(at).strftime("%Y-%m-%d %H:%M")
        hours = (time.time() - at) / 3600
        ago = f"{hours:.1f} ساعة" if hours < 48 else f"{hours / 24:.0f} يوم"
        st.markdown(
            f"<p class='meta'>آخر تصنيف: {when} (قبل {ago})</p>",
            unsafe_allow_html=True,
        )

    st.write("")

    if SUMMARY_JSON.exists():
        s = json.loads(SUMMARY_JSON.read_text(encoding="utf-8"))
        k = s["kpis"]

        total, cats = categories(s)
        failed = f"، و{s['failed_rows']} فشل تصنيفها" if s["failed_rows"] else ""
        st.markdown(
            chart(
                "تصنيف الردود ",
                "كل الأرقام بعده عن الشكاوى فقط؛ الاستفسارات وغير المحدد مستبعدة من التحليل",
                cats,
                f"{total} رد{failed}",
            ),
            unsafe_allow_html=True,
        )

        review_status = config.BASE_DIR / "output/prompt1_controlled/training_review_status.json"
        if review_status.exists():
            status = json.loads(review_status.read_text(encoding="utf-8"))
            report_path = status.get("retrained_model_report")
            if report_path:
                from pathlib import Path

                comparison_report = json.loads(Path(report_path).read_text(encoding="utf-8"))
                current_inputs = all(
                    Path(path).exists()
                    and hashlib.sha256(Path(path).read_bytes()).hexdigest() == expected
                    for path, expected in comparison_report["input_hashes"].items()
                )
                if current_inputs and not status.get("model_requires_retraining", True):
                    comparison_path = Path(report_path).parent / "three_model_comparison.csv"
                    with comparison_path.open(encoding="utf-8-sig", newline="") as handle:
                        comparison_rows = list(csv.DictReader(handle))
                    deepseek_model = "deepseek/deepseek-v4.1-flash-1017"
                    sample_size = len(comparison_rows)
                    agreement = sum(row["ML"] == row[deepseek_model] for row in comparison_rows)
                    base_note = f"{sample_size} تغريدة (test) · يتفق النموذجان في {100 * agreement / sample_size:.1f}% منها"
                    c_llm, c_ml = st.columns(2)
                    for column, model_name, title in [
                        (c_llm, deepseek_model, "DeepSeek (Prompt 1) على test"),
                        (c_ml, "ML", "ML — E5-large + SVM على test"),
                    ]:
                        metrics = comparison_report["metrics"][model_name]
                        distribution = [
                            {"label": label,
                             "count": sum(row[model_name] == label for row in comparison_rows),
                             "pct": round(100 * sum(row[model_name] == label for row in comparison_rows) / sample_size, 1)}
                            for label in taxonomy.CATEGORIES
                        ]
                        missing = sum(not row[model_name] for row in comparison_rows)
                        if missing:
                            distribution.append({"label": "بدون إجابة", "count": missing,
                                                 "pct": round(100 * missing / sample_size, 1)})
                        note = f"الدقة مقابل التصنيف البشري: {metrics['accuracy_pct']:.2f}% · {metrics['correct']} من {sample_size} صحيحة"
                        with column:
                            st.markdown(chart(title, note, distribution, base_note), unsafe_allow_html=True)
                    st.caption("المقارنة على نفس عينة test والليبلات البشرية المراجعة. رد DeepSeek المقطوع محسوب ضمن الأخطاء.")
                else:
                    st.warning("تغيّرت بيانات التدريب أو التقييم؛ يلزم تحديث المقارنة قبل عرض النتائج.")

        st.write("")
        m1, m2, m3, m4 = st.columns(4)
        with m1:
            st.markdown(
                card(
                    "إجمالي الشكاوى",
                    s["total_complaints"],
                    f"من {total} رد",
                ),
                unsafe_allow_html=True,
            )
        with m2:
            st.markdown(
                card(
                    "عدد المشتكين",
                    k["distinct_authors"],
                    f"متوسط {k['avg_complaints_per_author']} شكوى لكل مستخدم",
                ),
                unsafe_allow_html=True,
            )
        with m3:
            st.markdown(
                card(
                    "المشتكون المتكررون",
                    f"{k['repeat_complainer_pct']}%",
                    f"{k['repeat_complainers']} مستخدم اشتكى أكثر من مرة",
                ),
                unsafe_allow_html=True,
            )
        with m4:
            st.markdown(
                card(
                    "غير محددة الجهة",
                    f"{k['unclear_entity_pct']}%",
                    "مؤشر على وضوح الشكاوى ودقة التصنيف",
                ),
                unsafe_allow_html=True,
            )

        st.write("")
        g1, g2 = st.columns(2)
        with g1:
            st.markdown(
                chart(
                    "توزيع أنواع الشكاوى",
                    "مرتبة من الأكثر إلى الأقل",
                    s["complaint_type_distribution"],
                    f"{s['total_complaints']} شكوى",
                ),
                unsafe_allow_html=True,
            )
        with g2:
            st.markdown(
                chart(
                    "توزيع الجهات المسؤولة",
                    "الجهة التي يظهر من نص الشكوى أنها سبب المشكلة",
                    s["responsible_entity_distribution"],
                    f"{s['total_complaints']} شكوى",
                ),
                unsafe_allow_html=True,
            )

        st.markdown(
            chart(
                "توزيع الإدارات",
                "شكاوى الصندوق فقط — أساس مختلف عن الرسمين أعلاه",
                s["department_distribution"],
                f"{s['complaints_routed_to_departments']} شكوى مسؤولها الصندوق",
            ),
            unsafe_allow_html=True,
        )

        with st.expander("عرض الأرقام كجدول"):
            st.markdown(
                table("أنواع الشكاوى", s["complaint_type_distribution"])
                + table("الجهات المسؤولة", s["responsible_entity_distribution"])
                + table("الإدارات", s["department_distribution"]),
                unsafe_allow_html=True,
            )
    else:
        st.info("لا يوجد ملخص. شغّل مرحلة analyze من سطر الأوامر.")

    if REPORT_JSON.exists() and fresh is not None and REPORT_JSON.stat().st_mtime < fresh:
        st.warning("التقرير التنفيذي أقدم من آخر تصنيف. لتحديثه شغّل: python main.py --stages report")

    if REPORT_JSON.exists() and (
        fresh is None or REPORT_JSON.stat().st_mtime >= fresh
    ):
        r = json.loads(REPORT_JSON.read_text(encoding="utf-8"))

        insights = "".join(
            f"<div class='insight'><div class='insight-num'>{i}</div><div>{html.escape(x)}</div></div>"
            for i, x in enumerate(r.get("key_insights", []), 1)
        )
        st.markdown(
            f"<div class='section'>"
            f"<div class='section-title'>الرؤى الرئيسية</div>"
            f"<div class='section-note'>مستخرجة من الإحصاءات أعلاه — كل رقم مذكور فيها وارد حرفيًا في الملخص</div>"
            f"{insights}</div>",
            unsafe_allow_html=True,
        )

        recs = "".join(rec_card(i, x) for i, x in enumerate(r.get("recommendations", []), 1))
        st.markdown(
            f"<div class='section'>"
            f"<div class='section-title'>التوصيات التنفيذية</div>"
            f"<div class='section-note'>توصية لكل رؤية أعلاه وبنفس رقمها — الأحجام متداخلة، "
            f"فالشكوى الواحدة قد تدخل في أكثر من نمط</div>"
            f"{recs}</div>",
            unsafe_allow_html=True,
        )
    else:
        st.info("لا يوجد تقرير. شغّل مرحلة report من سطر الأوامر.")
