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
    "أخرى",
]

COMPLAINT = "شكوى"
INQUIRY = "استفسار"
UNSPECIFIED = "غير محدد"
CATEGORIES = [COMPLAINT, INQUIRY, UNSPECIFIED]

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
NOT_APPLICABLE = "N/A"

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
