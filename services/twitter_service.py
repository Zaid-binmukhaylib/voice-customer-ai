from __future__ import annotations

import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests

sys.path.append(str(Path(__file__).resolve().parent.parent))

import config


def _get(path, params):
    url = f"{config.REDFX_BASE_URL.rstrip('/')}{path}"
    resp = requests.get(url, params=params, timeout=45)

    if resp.status_code != 200:
        raise RuntimeError(f"خطأ من REDF-X API ({resp.status_code}): {resp.text[:300]}")

    return resp.json()


def fetch_source_tweets(username):
    return _get("/api/user-tweets", {"input": username}).get("Entities") or []


def fetch_replies(tweet_id):
    return _get("/api/tweet-replies", {"tweet_id": tweet_id}).get("Entities") or []


def fetch_complaints(username=None, max_tweets=100):
    username = (username or config.X_TARGET_USERNAME).lstrip("@")
    if not username:
        raise RuntimeError("لم يُحدَّد اسم المستخدم (X_TARGET_USERNAME).")

    sources = fetch_source_tweets(username)
    print(f"وُجدت {len(sources)} تغريدة للحساب @{username}")

    collected = []
    seen = set()

    for source in sources:
        if len(collected) >= max_tweets:
            break

        parent_id = source.get("tweet_id", "")
        for reply in fetch_replies(parent_id):
            reply_id = reply.get("tweet_id", "")
            author = reply.get("screen_name", "")

            if author.lower() == username.lower():
                continue
            if not reply_id or reply_id in seen:
                continue
            seen.add(reply_id)

            collected.append(
                {
                    "id": reply_id,
                    "created_at": datetime.fromtimestamp(
                        reply.get("timestamp", 0), tz=timezone.utc
                    ).isoformat(),
                    "author_username": author,
                    "text": reply.get("tweet", "").replace("\n", " ").strip(),
                    "conversation_id": parent_id,
                }
            )

            if len(collected) >= max_tweets:
                break

        print(f"   جُمِعت {len(collected)} شكوى/استفسار حتى الآن...")

    return collected[:max_tweets]


def save_tweets(tweets, path=None):
    path = path or config.TWEETS_CSV
    df = pd.DataFrame(tweets)
    df.to_csv(path, index=False, encoding="utf-8-sig")
    print(f"حُفِظت {len(df)} تغريدة في {path}")
    return path


def run(max_tweets=100):
    return save_tweets(fetch_complaints(max_tweets=max_tweets))


if __name__ == "__main__":
    run()
