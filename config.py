import os
import sys
from pathlib import Path

from dotenv import load_dotenv

# إصلاح ترميز كونسول ويندوز: بدونه يظهر العربي ملخبطاً وتُسقِط الأسهم البرنامج.
# موضعه هنا لأن كل وحدات المشروع تستورد config، فيسري عليها جميعاً.
if sys.platform == "win32":
    import ctypes

    ctypes.windll.kernel32.SetConsoleOutputCP(65001)
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

BASE_DIR = Path(__file__).resolve().parent
TWEETS_CSV = BASE_DIR / "data" / "tweets.csv"

load_dotenv(BASE_DIR / ".env")

X_TARGET_USERNAME = os.getenv("X_TARGET_USERNAME", "redfksa")

REDFX_BASE_URL = os.getenv("REDFX_BASE_URL", "http://51.158.61.227:9090")

QWEN_API_KEY = os.getenv("QWEN_API_KEY", "")
QWEN_MODEL = os.getenv("QWEN_MODEL", "Qwen/Qwen3.7-Max")
QWEN_BASE_URL = os.getenv("QWEN_BASE_URL", "https://api.together.xyz/v1")
