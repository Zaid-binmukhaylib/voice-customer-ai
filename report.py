import json
import re

import analytics
import config
from services import taxonomy
from services.qwen_service import ask

REPORT_JSON = config.BASE_DIR / "output" / "executive_report.json"

P3 = (config.BASE_DIR / "prompts" / "prompt_3_executive_report.txt").read_text(
    encoding="utf-8"
)

ALLOWED_DEPARTMENTS = taxonomy.DEPARTMENTS + ["غير محدد"]

_NUMBER = re.compile(r"\d+(?:\.\d+)?")


def _check(report, summary_text):
    warnings = []

    insights = report.get("key_insights", [])
    recs = report.get("recommendations", [])

    if not 3 <= len(insights) <= 5:
        warnings.append(f"عدد الرؤى {len(insights)} خارج المدى المطلوب (3-5)")
    if not 3 <= len(recs) <= 5:
        warnings.append(f"عدد التوصيات {len(recs)} خارج المدى المطلوب (3-5)")

    for rec in recs:
        dept = rec.get("department", "")
        if dept not in ALLOWED_DEPARTMENTS:
            warnings.append(f"إدارة خارج القائمة: {dept!r}")

        # scale لازم يكون عددًا صحيحًا: "24 (54.5%)" نصًّا يكسر أي فرز أو جمع لاحق
        scale = rec.get("scale")
        if not isinstance(scale, int) or isinstance(scale, bool):
            warnings.append(f"scale ليس عددًا صحيحًا: {scale!r}  في: {dept}")

    source = set(_NUMBER.findall(summary_text))
    for text in insights + [r.get("rationale", "") for r in recs]:
        for num in _NUMBER.findall(text):
            if num not in source:
                warnings.append(f"رقم غير وارد في الإحصاءات: {num} في: {text[:60]}...")

    return warnings


def run():
    summary = analytics.compute()
    summary_text = analytics.as_text(summary)

    raw = ask(P3.replace("{{summary}}", summary_text))
    report = json.loads(raw[raw.find("{"): raw.rfind("}") + 1])

    warnings = _check(report, summary_text)

    REPORT_JSON.parent.mkdir(exist_ok=True)
    REPORT_JSON.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print("=" * 70)
    print("الرؤى الرئيسية")
    print("=" * 70)
    for i, insight in enumerate(report.get("key_insights", []), 1):
        print(f"{i}. {insight}")

    print()
    print("=" * 70)
    print("التوصيات التنفيذية")
    print("=" * 70)
    for i, rec in enumerate(report.get("recommendations", []), 1):
        print(f"{i}. [{rec.get('department','')}]")
        print(f"   الإجراء : {rec.get('action','')}")
        print(f"   المبرر  : {rec.get('rationale','')}")
        print()

    print(f"حُفِظ التقرير في {REPORT_JSON}")

    if warnings:
        print()
        print("ملاحظات على مخرج الموديل:")
        for w in warnings:
            print(f"   - {w}")
    return report


if __name__ == "__main__":
    run()
