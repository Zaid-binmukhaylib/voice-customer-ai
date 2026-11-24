import os
import sys
from pathlib import Path

from dotenv import load_dotenv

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

X_TARGET_USERNAME = os.getenv("X_TARGET_USERNAME", "RedfKsaCC")

X_BEARER_TOKEN = os.getenv("X_BEARER_TOKEN", "")

LLM_API_KEY = os.getenv("LLM_API_KEY", "")
LLM_MODEL = os.getenv("LLM_MODEL", "deepseek/deepseek-v4.1-flash-1017")
PROMPT1_TEMPERATURE = 0.4
PROMPT3_TEMPERATURE = 0.4
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "https://openrouter.ai/api/v1")
