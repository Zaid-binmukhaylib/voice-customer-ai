import html
import json
import time
from datetime import datetime

import streamlit as st

import analytics
import config
from services import taxonomy

st.set_page_config(
    page_title="صوت العميل — صندوق التنمية العقارية",
    page_icon="🏠",
    layout="wide",
)

RESULTS_CSV = config.BASE_DIR / "output" / "results.csv"
SUMMARY_JSON = config.BASE_DIR / "output" / "summary.json"
REPORT_JSON = config.BASE_DIR / "output" / "executive_report.json"
PROMPTS = [
    config.BASE_DIR / "prompts" / "prompt_1_classify.txt",
    config.BASE_DIR / "prompts" / "prompt_2_rootcause.txt",
    config.BASE_DIR / "prompts" / "prompt_3_executive_report.txt",
]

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
.meta-warn {
    background: #fff8e6;
    border: 1px solid #ffe08a;
    border-radius: 10px;
    padding: 11px 14px;
    font-size: 13px;
    color: #7a5c00;
}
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


def card(label, value, sub=""):
    sub_html = f"<div class='card-sub'>{html.escape(sub)}</div>" if sub else ""
    return (
        f"<div class='card'>"
        f"<div class='card-label'>{html.escape(label)}</div>"
        f"<div class='card-value'>{html.escape(str(value))}</div>"
        f"{sub_html}</div>"
    )


def freshness():
    if not RESULTS_CSV.exists():
        return None
    at = RESULTS_CSV.stat().st_mtime
    newest = max(p.stat().st_mtime for p in PROMPTS if p.exists())
    return at, newest > at


COST_PER_ROW = 0.0071


def classify_cost():
    if not config.TWEETS_CSV.exists():
        return None, 0
    rows = sum(1 for _ in config.TWEETS_CSV.open(encoding="utf-8-sig")) - 1
    return rows * COST_PER_ROW, rows


if "calls" not in st.session_state:
    st.session_state.calls = 0

st.markdown(
    "<div class='redf-header'>"
    "<h1>صوت العميل</h1>"
    "<p>تحليل شكاوى المستفيدين — صندوق التنمية العقارية</p>"
    "</div>",
    unsafe_allow_html=True,
)

tab_try, tab_analysis = st.tabs(["تجربة شكوى", "التحليل والرؤى"])


with tab_try:
    st.markdown(
        "<p class='meta'>الصق شكوى لتشغيل البرومت الأول (التصنيف) ثم الثاني (التوجيه).</p>",
        unsafe_allow_html=True,
    )

    text = st.text_area("نص الشكوى", height=150, placeholder="الصق نص الشكوى هنا...")

    c_run, c_meta = st.columns([1, 4])
    with c_run:
        run = st.button("صنّف الشكوى", type="primary", width="stretch")
    with c_meta:
        st.markdown(
            f"<p class='meta' style='padding-top:9px'>استدعاءات الموديل في هذه الجلسة: "
            f"<b>{st.session_state.calls}</b></p>",
            unsafe_allow_html=True,
        )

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
                    complaint_type, entity = classify(cleaned)
                    st.session_state.calls += 1

                    skip = None
                    if entity != taxonomy.REDF:
                        skip = f"الجهة المسؤولة ({entity}) ليست الصندوق"
                    elif complaint_type in taxonomy.SKIP_ROUTING:
                        skip = f"نوع الشكوى ({complaint_type}) لا يُسنَد لإدارة"

                    department = assign_department(cleaned, complaint_type, entity)
                    if skip is None:
                        st.session_state.calls += 1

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
                        f"<div class='res'><div class='res-key'>نوع الشكوى — Prompt 1</div>"
                        f"<div class='res-val'>{html.escape(complaint_type)}</div></div>",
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
                    st.error("رفضه فلتر المحتوى في Qwen Max — الشكوى لم تُصنَّف.")
                else:
                    st.error(f"فشل التصنيف: {exc}")


with tab_analysis:
    fresh = freshness()
    if fresh is None:
        st.info("لا توجد نتائج بعد. شغّل التصنيف الكامل أولًا.")
    else:
        at, stale = fresh
        when = datetime.fromtimestamp(at).strftime("%Y-%m-%d %H:%M")
        hours = (time.time() - at) / 3600
        if stale:
            st.markdown(
                f"<div class='meta-warn'>البرومتات عُدّلت بعد آخر تصنيف. هذه الأرقام من تشغيل "
                f"بتاريخ {when} (قبل {hours:.1f} ساعة) ولا تعكس البرومتات الحالية.</div>",
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f"<p class='meta'>آخر تصنيف: {when} (قبل {hours:.1f} ساعة)</p>",
                unsafe_allow_html=True,
            )

    cost, rows = classify_cost()
    cost_label = f"‏~${cost:.2f}" if cost else "التكلفة"

    st.write("")
    b1, b2, b3 = st.columns(3)
    with b1:
        free = st.button("تحديث التحليل — مجاني", width="stretch")
    with b2:
        regen = st.button("إعادة توليد الرؤى — ‏~$0.002", width="stretch")
    with b3:
        full = st.button(f"إعادة التصنيف الكامل — {cost_label}", width="stretch")

    if free:
        with st.spinner("حساب الإحصاءات..."):
            analytics.run()
        st.rerun()

    if regen:
        with st.spinner("Prompt 3 — توليد الرؤى..."):
            import report

            report.run()
            st.session_state.calls += 1
        st.rerun()

    if full:
        st.session_state.confirm_full = True

    if st.session_state.get("confirm_full"):
        st.markdown(
            f"<div class='meta-warn'>سيعيد تصنيف {rows} شكوى ويستبدل النتائج الحالية. "
            f"التكلفة التقديرية ‏~${cost:.2f} والزمن ‏~{rows * 4.5 / 60:.0f} دقيقة. "
            f"التقدير مبني على قياس فعلي لبرومتاتك الحالية، وقد يزيد لو طالت الشكاوى.</div>",
            unsafe_allow_html=True,
        )
        y, n, _ = st.columns([1, 1, 3])
        with y:
            if st.button("تأكيد", type="primary", width="stretch"):
                import pipeline

                with st.spinner("جارٍ تصنيف كل الشكاوى..."):
                    out = pipeline.run()
                    st.session_state.calls += len(out)
                    analytics.run()
                st.session_state.confirm_full = False
                st.rerun()
        with n:
            if st.button("إلغاء", width="stretch"):
                st.session_state.confirm_full = False
                st.rerun()

    st.write("")

    if SUMMARY_JSON.exists():
        s = json.loads(SUMMARY_JSON.read_text(encoding="utf-8"))
        k = s["kpis"]

        excluded = [f"{s['excluded_not_complaints']} ليست شكوى"]
        if s["failed_rows"]:
            excluded.append(f"{s['failed_rows']} فشل تصنيفه")

        m1, m2, m3, m4 = st.columns(4)
        with m1:
            st.markdown(
                card(
                    "إجمالي الشكاوى",
                    s["total_complaints"],
                    f"من {s['total_rows_processed']} صف، مستبعد {' و'.join(excluded)}",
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
            st.dataframe(s["complaint_type_distribution"], width="stretch")
            st.dataframe(s["responsible_entity_distribution"], width="stretch")
            st.dataframe(s["department_distribution"], width="stretch")
    else:
        st.info("لا يوجد ملخص. اضغط تحديث التحليل.")

    if REPORT_JSON.exists():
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

        recs = "".join(
            f"<div class='rec'>"
            f"<div class='rec-dept'>{html.escape(x.get('department',''))}"
            f"<span class='rec-scale'>{x.get('scale', '؟')} شكوى</span></div>"
            f"<div class='rec-action'>{html.escape(x.get('action',''))}</div>"
            f"<div class='rec-why'>المبرر: {html.escape(x.get('rationale',''))}</div>"
            f"</div>"
            for x in r.get("recommendations", [])
        )
        st.markdown(
            f"<div class='section'>"
            f"<div class='section-title'>التوصيات التنفيذية</div>"
            f"<div class='section-note'>مرتبة حسب حجم الأثر</div>"
            f"{recs}</div>",
            unsafe_allow_html=True,
        )
    else:
        st.info("لا يوجد تقرير. اضغط إعادة توليد الرؤى.")
