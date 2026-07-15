import difflib

COMPLAINT_TYPES = [
    "عدم الرد أو ضعف المتابعة",
    "مشكلة تقنية أو إلكترونية",
    "مشكلة إشعارات السداد",
    "تأخر أو توقف الدعم السكني",
    "تأخر صرف القرض",
    "معاملة عالقة",
    "تبادل المسؤولية بين الجهات",
    "فك الرهن أو معاملات المتوفى",
    "استرجاع مبالغ",
    "عدم تنفيذ حكم قضائي",
    "شروط الاستحقاق أو رفض الطلب",
    "استفسار عام",
    "ليست شكوى",
    "أخرى",
]

ENTITIES = [
    "صندوق التنمية العقارية",
    "البنك الممول",
    "جهة أخرى",
    "غير محدد",
]

DEPARTMENTS = [
    "قطاع تجربة المواطن",
    "قطاع البرامج التمويلية",
    "قطاع الفروع",
    "قطاع العمليات والتحصيل",
    "الإدارة العامة لتقنية المعلومات",
    "الإدارة العامة للتسويق",
    "الإدارة العامة للشؤون القانونية",
    "أخرى",
]

REDF = "صندوق التنمية العقارية"
NOT_A_COMPLAINT = "ليست شكوى"
GENERAL_INQUIRY = "استفسار عام"
NOT_APPLICABLE = "N/A"

# أنواع لا تُسنَد لها إدارة — ليست شكوى تشغيلية تحتاج معالجة داخلية
SKIP_ROUTING = {NOT_A_COMPLAINT, GENERAL_INQUIRY}

_snaps = []


def snap(value, allowed, fallback):
    value = (value or "").strip()
    if value in allowed:
        return value

    match = difflib.get_close_matches(value, allowed, n=1, cutoff=0.6)
    result = match[0] if match else fallback
    _snaps.append((value, result))
    return result


def snaps():
    return list(_snaps)
