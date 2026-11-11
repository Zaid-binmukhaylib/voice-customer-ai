import sys

from pipeline import assign_department, classify
from services.preprocessing import clean_text
from services.taxonomy import NOT_APPLICABLE, snaps

TEXT = """ماهي مشاريع الخبر والدمام
"""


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
        category, complaint_type, entity = classify(cleaned)
    except Exception as exc:
        if "فلتر المحتوى" in str(exc):
            sys.exit("!! رفضه فلتر المحتوى في الموديل")
        raise

    print()
    print("Prompt 1 — التصنيف")
    print(f"   الفئة          : {category}")
    print(f"   نوع الشكوى     : {complaint_type}")
    print(f"   الجهة المسؤولة : {entity}")

    department = assign_department(cleaned, complaint_type, entity)

    print()
    print("Prompt 2 — التوجيه")
    if department == NOT_APPLICABLE:
        reason = "ليست شكوى" if category != "شكوى" else "الجهة ليست الصندوق"
        print(f"   الإدارة        : {department}  (تُخطّى — {reason})")
    else:
        print(f"   الإدارة        : {department}")

    for value, fixed in snaps():
        print(f"\n   تحذير: صُحّحت قيمة خارج القائمة: {value!r} إلى {fixed!r}")


if __name__ == "__main__":
    main()
