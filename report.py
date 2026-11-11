import json
import re
import time

import analytics
import config
from services import taxonomy
from services.llm_service import ask

REPORT_JSON = config.BASE_DIR / "output" / "executive_report.json"

# بدون /no_think يفكّر Qwen3 قبل ما يجاوب، ونبي الوضع العادي مثل برومت 1 و2
P3 = (config.BASE_DIR / "prompts" / "prompt_3_executive_report.txt").read_text(
    encoding="utf-8"
) + "\n\n/no_think"

_NUMBER = re.compile(r"\d+(?:\.\d+)?")
# مدة التنفيذ ("خلال 30 يومًا") ما لها أساس في الإحصاءات، والبرومت يمنعها
_DURATION = re.compile(r"\d+\s*(?:يوم|أيام|ايام|أسبوع|أسابيع|اسبوع|اسابيع|شهر|أشهر|اشهر)")
# إجراء يتعامل مع الشكاوى المعدودة نفسها شغل يومي، مو توصية تغيّر شي
_ROUTINE = re.compile(r"^\s*(?:حل|إغلاق|اغلاق|معالجة|إعداد قائمة|اعداد قائمة|إعداد تقرير|اعداد تقرير|تحليل|تشكيل|إنشاء فريق|انشاء فريق)")
# أفعال ما تقول وش يتغيّر بالضبط
_VAGUE = re.compile(r"تحسين|تعزيز|تطوير|تفعيل")
# "جهة مسؤولة" ما تسمّي أحدًا. كلمة مستقلة بس، عشان ما تنمسك "مواجهة" و"واجهة"
_JIHA = re.compile(r"(?:^|\s)[وبل]?(?:ال)?جهة")
# كلمات تدّعي سببًا لا يراه الموديل في الأرقام، والبرومت يمنعها
_CAUSE = re.compile(r"[يت]شير|[يت]عكس|[يت]ظهر|[يت]دل|سبب|ضعف|ضعيف|قصور|فجوة|خلل|غموض|تداخل")
# تقديرات مثل "أكثر من نصف" يختلقها الموديل بدل ما يذكر الرقمين من نفس السطر
_APPROX = re.compile(r"نصف|أغلب|اغلب|معظم|غالبية|ثلث|ربع|جزء\S* كبير|نسبة كبيرة|عدد كبير|بشكل كبير")
_TASHKEEL = re.compile(r"[ً-ْ]")
# "أخرى" تجي في الكلام العادي ("شكوى أخرى")، فما نعدّها اسم إدارة
_DEPARTMENTS = [d for d in taxonomy.DEPARTMENTS if d != "أخرى"]
MAX_WORDS = {"رؤية": 45, "إجراء": 35, "مبرر": 30}
RETRIES = 3


def _plain(text):
    # أسماء الأنواع نفسها فيها "ضعف" و"الجهات"، فنشيلها قبل فحص الكلمات
    plain = _TASHKEEL.sub("", text)
    for label in taxonomy.COMPLAINT_TYPES:
        plain = plain.replace(label, "")
    return plain


def _check(report, summary_text, n_patterns):
    warnings = []

    insights = report.get("key_insights", [])
    recs = report.get("recommendations", [])
    actions = [rec.get("action", "") for rec in recs]
    rationales = [rec.get("rationale", "") for rec in recs]

    # رؤية وتوصية لكل سطر من الأنماط الرئيسية، وبنفس الترتيب تُلحق بالتوصية بيانات نمطها
    if len(insights) != n_patterns:
        warnings.append(f"عدد الرؤى {len(insights)} والمطلوب {n_patterns}، رؤية لكل نمط")
    if len(recs) != n_patterns:
        warnings.append(f"عدد التوصيات {len(recs)} والمطلوب {n_patterns}، توصية لكل نمط")

    source = set(_NUMBER.findall(summary_text))
    fields = [("رؤية", t) for t in insights] + [("إجراء", t) for t in actions] + [("مبرر", t) for t in rationales]
    for kind, text in fields:
        for num in _NUMBER.findall(text):
            if num not in source:
                warnings.append(f"رقم غير وارد في الإحصاءات: {num} في: {text[:60]}...")
        if len(text.split()) > MAX_WORDS[kind]:
            warnings.append(f"{kind} أطول من {MAX_WORDS[kind]} كلمة: {text[:60]}...")
        # الإحصاءات فيها أشخاص وشكاوى، مو ملفات الصندوق، والكلمة تلخبط القارئ
        if "ملف" in text:
            warnings.append(f"كلمة ملف، اكتب مستفيد أو حالة: {text[:60]}...")
        word = _APPROX.search(_plain(text))
        if word:
            warnings.append(f"تقدير بدل الرقم ({word.group()}): {text[:60]}...")

    for text in insights + rationales:
        word = _CAUSE.search(_plain(text))
        if word:
            warnings.append(f"عبارة تدّعي سببًا ({word.group()}): {text[:60]}...")

    for text in insights:
        if re.match(r"\s*\d", text):
            warnings.append(f"رؤية تبدأ برقم، ابدأها بموضوعها: {text[:60]}...")

    for action in actions:
        plain = _plain(action)
        if _DURATION.search(action):
            warnings.append(f"مدة تنفيذ لا أساس لها في الإحصاءات: {action[:60]}...")
        if _ROUTINE.search(plain):
            warnings.append(f"إجراء يعالج الشكاوى المعدودة فقط ولا يغيّر شيئًا: {action[:60]}...")
        word = _VAGUE.search(plain)
        if word:
            warnings.append(f"فعل لا يقول ما الذي يتغيّر ({word.group()}): {action[:60]}...")
        if _JIHA.search(plain):
            warnings.append(f"كلمة جهة لا تسمّي أحدًا، اكتب موظف مسمّى أو مسؤول حالة: {action[:60]}...")
        # الإدارة المالكة تُلحق من البيانات وتظهر فوق الإجراء، فذكرها فيه قد يناقضها
        named = [d for d in _DEPARTMENTS if d in action]
        if named:
            warnings.append(f"الإجراء يذكر إدارة ({named[0]})، والبطاقة تعرض الإدارة المالكة: {action[:60]}...")

    return warnings


def _attach(report, patterns):
    # الإدارة المالكة والحجم ومؤشر المتابعة محسوبة في analytics لكل نمط،
    # فتُلحق بتوصيته حسب الترتيب بدل ما ينسخها الموديل
    report["recommendations"] = [
        {
            "department": p["department"],
            "partner": p["partner"],
            "action": rec.get("action", ""),
            "rationale": rec.get("rationale", ""),
            "indicator": p["indicator"],
            "scale": p["scale"],
        }
        for rec, p in zip(report.get("recommendations", []), patterns)
    ]
    return report


def _ask_report(user):
    # انقطاع الاتصال يصير أحيانًا مع الردود الطويلة، فنعيد المحاولة بدل ما توقف السلسلة
    for attempt in range(3):
        try:
            raw = ask(P3, user)
            return json.loads(raw[raw.find("{"): raw.rfind("}") + 1])
        except Exception:
            if attempt == 2:
                raise
            time.sleep(10 * (attempt + 1))


def run():
    summary = analytics.compute()
    summary_text = analytics.as_text(summary)
    patterns = summary["patterns"]

    # لو خالف المخرج القواعد نرجّع له الملاحظات ليعيد الكتابة، ونحتفظ بأقل نسخة ملاحظات
    report = _ask_report(summary_text)
    warnings = _check(report, summary_text, len(patterns))
    for _ in range(RETRIES):
        if not warnings:
            break
        feedback = "\n".join(f"- {w}" for w in warnings)
        retry = _ask_report(
            f"{summary_text}\n\nمسودتك السابقة:\n{json.dumps(report, ensure_ascii=False)}\n\n"
            f"خالفت المسودة هذه القواعد. أعد كتابة التقرير كاملًا بعد إصلاحها:\n{feedback}"
        )
        retry_warnings = _check(retry, summary_text, len(patterns))
        if len(retry_warnings) < len(warnings):
            report, warnings = retry, retry_warnings

    report = _attach(report, patterns)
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
    for i, rec in enumerate(report["recommendations"], 1):
        partner = f" مع {rec['partner']}" if rec["partner"] else ""
        print(f"{i}. [{rec['department']}{partner}] — {rec['scale']} شكوى")
        print(f"   الإجراء : {rec['action']}")
        print(f"   المبرر  : {rec['rationale']}")
        print(f"   المؤشر  : {rec['indicator']}")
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
