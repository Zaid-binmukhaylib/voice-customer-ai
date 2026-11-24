import json
import re
import time

import analytics
import config
from services import taxonomy
from services.llm_service import ask

REPORT_JSON = config.BASE_DIR / "output" / "executive_report.json"
PROMPT_PATH = config.BASE_DIR / "prompts" / "prompt_3_executive_report.txt"

MIN_INSIGHTS, MAX_INSIGHTS = 1, 5
MAX_WORDS = {"insight": 45}
FIELDS = ["insight", "evidence", "scale"]
RETRIES = 3
QUOTE_WORDS = 6  # Six consecutive words from an example = a quote; examples are for context only and never appear in the report
MAX_NUMBERS = 6  # An insight crowded with numbers can't be read at a glance
LEAD_WORDS = 3  # Minimum words before the first number, after removing the type or bank name
BANKS = list(analytics.BANKS)

_NUMBER = re.compile(r"\d+(?:\.\d+)?")
_TASHKEEL = re.compile(r"[ً-ْ]")
# Words that claim a cause the model cannot see in the numbers
_CAUSE = re.compile(r"[يت]شير|[يت]عكس|[يت]ظهر|[يت]دل|سبب|ضعف|ضعيف|قصور|فجوة|خلل|غموض|تداخل")
# Approximations such as "more than half" instead of the number itself
_APPROX = re.compile(r"نصف|أغلب|اغلب|معظم|غالبية|غالبا|ثلث|ربع|جزء\S* كبير|نسبة كبيرة|عدد كبير|بشكل كبير")
# Insights describe the situation; decisions belong to leadership
_ADVICE = re.compile(r"يجب|ينبغي|نوصي|يوصى|يُوصى|يتطلب|يقتضي|يستدعي|على الصندوق")
# Entity is not department: a complaint is attributed to the fund or a bank, and routed to a department
_ENTITY_AS_DEPT = re.compile(r"سند[^،.؛:]{0,25}إلى (?:صندوق التنمية العقارية|البنك الممول)")
# Examples are for context only: mentioning them in an insight means they leaked into the report
_MENTIONS_EXAMPLES = re.compile(r"الأمثلة|الامثلة|أمثلة|امثلة|مثال")
_EXAMPLE_REF = re.compile(r"\[?م\d+\]?")


def load_prompt(path=PROMPT_PATH):
    return path.read_text(encoding="utf-8")


def _normalize(text):
    return " ".join(_TASHKEEL.sub("", str(text)).split())


def _plain(text):
    # Type names themselves contain words like "ضعف" and "الجهات", so strip them before checking words
    plain = _TASHKEEL.sub("", text)
    for label in taxonomy.COMPLAINT_TYPES:
        plain = plain.replace(label, "")
    return plain


def split_summary(summary_text):
    """Split the statistics from the examples section: evidence may only be quoted from the statistics."""
    start = summary_text.find(analytics.EXAMPLES_HEADER)
    if start < 0:
        return summary_text, ""
    return summary_text[:start], summary_text[start:]


def _copied(text, example_text):
    words = text.split()
    for i in range(len(words) - QUOTE_WORDS + 1):
        chunk = " ".join(words[i:i + QUOTE_WORDS])
        if chunk in example_text:
            return chunk
    return None


def _unmark(line):
    # Summary lines start with "- " or "3. "; the model sometimes copies that prefix and sometimes doesn't
    return re.sub(r"^\s*(?:[-•]\s*|\d+\.\s+)", "", line)


def _check_insight(n, f, summary, lines, example_text=""):
    warnings = []
    say = lambda message: warnings.append(f"الرؤية {n}: {message}")

    missing = [k for k in FIELDS if k not in f]
    if missing:
        say(f"حقول ناقصة: {', '.join(missing)}")
        return warnings
    insight = str(f["insight"])

    # Evidence: every snippet is quoted verbatim from the statistics (not the examples), and every number
    # in the insight appears in its own evidence
    evidence = f["evidence"] if isinstance(f["evidence"], list) else []
    if not evidence:
        say("بلا أدلة، انقل مقطعًا واحدًا على الأقل من الملخص")
    quotes = [_unmark(_normalize(q)) for q in evidence]
    for quote in quotes:
        if any(line.startswith(quote) for line in lines):
            continue
        if quote and quote in summary:
            # A snippet from the middle of a line doesn't tell a reviewer which type or bank it refers to
            say(f"الدليل مقطع من وسط سطر؛ انقله من أول السطر (مع اسم النوع أو البنك): {quote[:70]}")
        elif quote and quote in example_text:
            say(f"دليل منقول من الأمثلة، والأدلة تُنقل من الإحصاءات فقط: {quote[:70]}")
        else:
            say(f"دليل غير موجود حرفيًا في الملخص: {quote[:70]}")
    numbers = set(_NUMBER.findall(" ".join(quotes)))
    used = _NUMBER.findall(insight)
    for num in used:
        if num not in numbers:
            say(f"الرقم {num} في الرؤية غير موجود في أدلتها")
    if len(used) > MAX_NUMBERS:
        say(f"في الرؤية {len(used)} أرقام، والحد {MAX_NUMBERS}؛ أبقِ الأرقام التي تحمل الفكرة فقط")
    if "المنشورات المصدر" in _normalize(insight):
        say('عبارة "المنشورات المصدر" في الرؤية، اكتب "تحت N منشورًا"')
    if not isinstance(f["scale"], int) or str(f["scale"]) not in numbers:
        say(f"scale ({f['scale']}) يجب أن يكون عددًا صحيحًا من أدلة هذه الرؤية")

    for key, limit in MAX_WORDS.items():
        if len(str(f[key]).split()) > limit:
            say(f"{key} أطول من {limit} كلمة")
    # Examples are for context only: no references to them and no quoting from them
    if _EXAMPLE_REF.search(insight) or _MENTIONS_EXAMPLES.search(insight):
        say("الرؤية تشير إلى الأمثلة؛ الأمثلة للفهم فقط ولا تظهر في التقرير")
    # Type names are headings in the examples section, so remove them before searching for quoted text
    chunk = _copied(_normalize(_plain(insight)), example_text)
    if chunk:
        say(f"الرؤية تنقل نص مثال ({chunk})؛ الرؤية تُبنى من الإحصاءات فقط")
    if "ملف" in insight:
        say("كلمة ملف في الرؤية، اكتب مستفيد أو حالة")
    word = _APPROX.search(_plain(insight))
    if word:
        say(f"تقدير بدل الرقم ({word.group()}) في الرؤية")
    word = _ADVICE.search(_plain(insight))
    if word:
        say(f"صيغة توصية ({word.group()}) في الرؤية؛ الرؤية تصف الوضع والقرار للقيادة")

    word = _CAUSE.search(_plain(insight))
    if word:
        say(f"عبارة تدّعي سببًا ({word.group()}) في الرؤية")
    if re.match(r"\s*\d", insight):
        say("الرؤية تبدأ برقم، ابدأها بموضوعها")
    # The idea must be stated before the first number, not just the type name followed by numbers
    lead = _plain(re.split(r"\d", insight, maxsplit=1)[0])
    for bank in BANKS:
        lead = lead.replace(bank, "")
    if len(re.findall(r"[^\W\d_]{2,}", lead)) < LEAD_WORDS:
        say("الرؤية تنتقل من موضوعها إلى الأرقام مباشرة؛ قل الفكرة بكلمات قليلة قبل أول رقم")
    if _ENTITY_AS_DEPT.search(_normalize(insight)):
        say("الرؤية تجعل الجهة (الصندوق أو البنك الممول) إدارة أُسندت إليها الشكاوى؛ الشكوى تُنسب إلى جهة وتُسند إلى إدارة")
    return warnings


def _insights(report):
    # "findings" is the field name in the older version of the prompt
    return report.get("insights", report.get("findings"))


def check(report, summary_text):
    insights = _insights(report)
    if not isinstance(insights, list):
        return ["المخرج بلا قائمة insights"]
    warnings = []
    if not MIN_INSIGHTS <= len(insights) <= MAX_INSIGHTS:
        warnings.append(f"عدد الرؤى {len(insights)}، والمسموح من {MIN_INSIGHTS} إلى {MAX_INSIGHTS}")
    stats, example_text = split_summary(summary_text)
    summary, example_text = _normalize(stats), _normalize(example_text)
    lines = [_unmark(_normalize(line)) for line in stats.splitlines() if line.strip()]
    for n, f in enumerate(insights, 1):
        warnings += (_check_insight(n, f, summary, lines, example_text)
                     if isinstance(f, dict) else [f"الرؤية {n} ليست كائنًا"])
    return warnings


def _ask(prompt, user, temperature):
    # Connections sometimes drop on long responses, so retry instead of stopping the pipeline
    for attempt in range(3):
        try:
            raw = ask(prompt, user, temperature=temperature)
            return json.loads(raw[raw.find("{"): raw.rfind("}") + 1])
        except Exception:
            if attempt == 2:
                raise
            time.sleep(10 * (attempt + 1))


def generate(summary_text, prompt=None, temperature=None):
    """Request insights; if they break the rules, send the feedback back to the model to rewrite.

    Returns the version with the fewest issues, its issues, and the issues of every attempt in order.
    """
    prompt = prompt or load_prompt()
    temperature = config.PROMPT3_TEMPERATURE if temperature is None else temperature
    report = _ask(prompt, summary_text, temperature)
    warnings = check(report, summary_text)
    history = [warnings]
    while warnings and len(history) <= RETRIES:
        feedback = "\n".join(f"- {w}" for w in warnings)
        retry = _ask(
            prompt,
            f"{summary_text}\n\nYour previous draft:\n{json.dumps(report, ensure_ascii=False)}\n\n"
            f"The draft broke these rules. Rewrite the whole JSON after fixing them:\n{feedback}",
            temperature,
        )
        retry_warnings = check(retry, summary_text)
        history.append(retry_warnings)
        if len(retry_warnings) < len(warnings):
            report, warnings = retry, retry_warnings
    return report, warnings, history


def to_display(report):
    return {
        "key_insights": [
            {k: f.get(k, "") for k in ["insight", "scale", "evidence"]}
            for f in _insights(report) or [] if isinstance(f, dict)
        ],
    }


def run():
    summary_text = analytics.as_text(analytics.compute())
    report, warnings, _ = generate(summary_text)
    display = to_display(report)
    REPORT_JSON.parent.mkdir(exist_ok=True)
    REPORT_JSON.write_text(json.dumps(display, ensure_ascii=False, indent=2), encoding="utf-8")

    print("=" * 70)
    print("الرؤى الرئيسية")
    print("=" * 70)
    for i, x in enumerate(display["key_insights"], 1):
        print(f"{i}. {x['insight']}  [{x['scale']} شكوى]")
        print()

    print(f"حُفِظ التقرير في {REPORT_JSON}")

    if warnings:
        print()
        print("ملاحظات على مخرج الموديل:")
        for w in warnings:
            print(f"   - {w}")
    return display


if __name__ == "__main__":
    run()
