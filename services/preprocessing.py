import re

TASHKEEL = re.compile(r"[ؐ-ًؚ-ٰٟۖ-ۭ]")
TATWEEL = "ـ"
ARABIC_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")
LETTERS = str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا", "ة": "ه", "ى": "ي", "ؤ": "و", "ئ": "ي"})


def clean_text(text):
    text = str(text)
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"@\w+", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def normalize_for_ml(text):
    text = clean_text(text)
    text = re.sub(r"#", " ", text)
    text = TASHKEEL.sub("", text).replace(TATWEEL, "")
    text = text.translate(LETTERS).translate(ARABIC_DIGITS)
    text = re.sub(r"([^\W\d_])\1{2,}", r"\1", text)
    text = re.sub(r"[?؟]+", " ؟ ", text)
    text = re.sub(r"!+", " ! ", text)
    text = re.sub(r"[^\w\s؟!\U0001F300-\U0001FAFF☀-➿]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text
