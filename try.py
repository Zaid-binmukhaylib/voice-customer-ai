r"""جرّب البرومت 1 و 2 على نص عربي.

الصق الشكوى بين علامات التنصيص الثلاثية في TEXT ثم شغّل:
    .\.venv\Scripts\python.exe try.py
"""

import sys

# إصلاح ترميز كونسول ويندوز (بدونه يظهر العربي ملخبطاً)
if sys.platform == "win32":
    import ctypes

    ctypes.windll.kernel32.SetConsoleOutputCP(65001)
sys.stdout.reconfigure(encoding="utf-8")

from pipeline import assign_department, classify
from services.preprocessing import clean_text
from services.taxonomy import NOT_APPLICABLE, snaps

# ================== الصق الشكوى هنا ==================
TEXT = """ماهي مشاريع الخبر والدمام
"""
# =====================================================


def main():
    text = TEXT.strip()
    if not text:
        sys.exit("لم تلصق أي نص في TEXT.")

    cleaned = clean_text(text)
    print("=" * 62)
    print("النص        :", text)
    print("بعد التنظيف :", cleaned)
    print("=" * 62)

    try:
        complaint_type, entity = classify(cleaned)
    except Exception as exc:
        if "فلتر المحتوى" in str(exc):
            sys.exit("!! رفضه فلتر المحتوى في Qwen Max")
        raise

    print()
    print("Prompt 1 — التصنيف")
    print(f"   نوع الشكوى     : {complaint_type}")
    print(f"   الجهة المسؤولة : {entity}")

    department = assign_department(cleaned, complaint_type, entity)

    print()
    print("Prompt 2 — التوجيه")
    if department == NOT_APPLICABLE:
        print(f"   الإدارة        : {department}  (تُخطّى — الجهة ليست الصندوق)")
    else:
        print(f"   الإدارة        : {department}")

    for value, fixed in snaps():
        print(f"\n   تحذير: صُحّحت قيمة خارج القائمة: {value!r} إلى {fixed!r}")


if __name__ == "__main__":
    main()
