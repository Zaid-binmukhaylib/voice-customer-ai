import pandas as pd
import requests

import config

API_URL = "https://api.x.com/2"

ERRORS = {
    401: "التوكن غير صالح — راجع X_BEARER_TOKEN في .env",
    402: "نفد رصيد X API — اشحن الرصيد من developer.x.com",
    403: "التطبيق لا يملك صلاحية القراءة — راجع إعدادات المشروع في developer.x.com",
    429: "تجاوزت حد الطلبات — انتظر ربع ساعة ثم أعد المحاولة",
}

TWEET_FIELDS = "created_at,conversation_id,author_id,note_tweet,referenced_tweets"


class OutOfCredit(RuntimeError):
    pass


def _get(path, params):
    if not config.X_BEARER_TOKEN:
        raise RuntimeError("لم يُحدَّد X_BEARER_TOKEN في .env")

    resp = requests.get(
        f"{API_URL}{path}",
        params=params,
        headers={"Authorization": f"Bearer {config.X_BEARER_TOKEN}"},
        timeout=45,
    )

    if resp.status_code != 200:
        reason = ERRORS.get(resp.status_code, resp.text[:300])
        error = OutOfCredit if resp.status_code == 402 else RuntimeError
        raise error(f"خطأ من X API ({resp.status_code}): {reason}")

    return resp.json()


def _usernames(page):
    return {u["id"]: u["username"] for u in page.get("includes", {}).get("users", [])}


def _to_row(tweet, usernames):
    text = (tweet.get("note_tweet") or {}).get("text") or tweet.get("text", "")
    return {
        "id": tweet["id"],
        "created_at": tweet.get("created_at", ""),
        "author_username": usernames.get(tweet.get("author_id"), ""),
        "text": text.replace("\n", " ").strip(),
        "conversation_id": tweet.get("conversation_id", ""),
    }


def _target_usernames():
    return [u.strip().lstrip("@") for u in config.X_TARGET_USERNAME.split(",") if u.strip()]


def build_query(usernames):
    # Mentions include replies too, because X adds the mention to every reply automatically
    mentions = " OR ".join(f"@{u}" for u in usernames)
    excluded = " ".join(f"-from:{u}" for u in usernames)
    return f"({mentions}) {excluded} -is:retweet"


def fetch_complaints(usernames=None, max_tweets=100):
    usernames = usernames or _target_usernames()
    if not usernames:
        raise RuntimeError("لم يُحدَّد اسم المستخدم (X_TARGET_USERNAME).")

    # Recent search only covers the last 7 days
    query = build_query(usernames)
    print(f"البحث عن المنشن والردود على {', '.join('@' + u for u in usernames)} خلال آخر 7 أيام")

    collected = []
    seen = set()
    next_token = None

    while len(collected) < max_tweets:
        params = {
            "query": query,
            "max_results": max(10, min(max_tweets - len(collected), 100)),
            "tweet.fields": TWEET_FIELDS,
            "expansions": "author_id",
            "user.fields": "username",
        }
        if next_token:
            params["next_token"] = next_token

        page = _get("/tweets/search/recent", params)
        usernames = _usernames(page)

        for tweet in page.get("data") or []:
            if tweet["id"] in seen:
                continue
            seen.add(tweet["id"])
            collected.append(_to_row(tweet, usernames))

        print(f"   جُمِعت {len(collected)} شكوى/استفسار حتى الآن...")

        next_token = page.get("meta", {}).get("next_token")
        if not next_token:
            break

    return collected[:max_tweets]


def fetch_replied_complaints(username=None, max_tweets=100, page_size=100, on_page=None):
    # The account's own replies, and for each reply the original tweet it answered.
    # The timeline reaches the last 3,200 tweets without the 7-day limit.
    username = (username or _target_usernames()[0]).lstrip("@")
    user_id = _get(f"/users/by/username/{username}", {})["data"]["id"]
    print(f"جلب التغريدات التي رد عليها @{username}")

    collected = []
    seen = set()
    next_token = None

    while len(collected) < max_tweets:
        params = {
            "max_results": max(5, min(page_size, 100)),
            "exclude": "retweets",
            "tweet.fields": TWEET_FIELDS,
            "expansions": "referenced_tweets.id,referenced_tweets.id.author_id",
            "user.fields": "username",
        }
        if next_token:
            params["pagination_token"] = next_token

        try:
            page = _get(f"/users/{user_id}/tweets", params)
        except OutOfCredit as exc:
            print(f"   توقف: {exc}")
            break

        usernames = _usernames(page)
        originals = {t["id"]: t for t in page.get("includes", {}).get("tweets", [])}

        for reply in page.get("data") or []:
            parent_id = next(
                (r["id"] for r in reply.get("referenced_tweets", []) if r["type"] == "replied_to"),
                None,
            )
            original = originals.get(parent_id)
            if not original or original.get("author_id") == user_id:
                continue
            if original["id"] in seen:
                continue
            seen.add(original["id"])
            collected.append(_to_row(original, usernames))

        print(f"   جُمِعت {len(collected)} شكوى/استفسار حتى الآن...")
        if on_page:
            on_page(collected)

        next_token = page.get("meta", {}).get("next_token")
        if not next_token:
            break

    return collected[:max_tweets]


def save_tweets(tweets, path=None):
    path = path or config.TWEETS_CSV
    df = pd.DataFrame(tweets)
    df.to_csv(path, index=False, encoding="utf-8-sig")
    print(f"حُفِظت {len(df)} تغريدة في {path}")
    return path


def merge_tweets(tweets, path=None):
    path = path or config.TWEETS_CSV
    new = pd.DataFrame(tweets, dtype=str)
    if path.exists():
        new = pd.concat([pd.read_csv(path, dtype=str), new])
    df = new.drop_duplicates(subset="id", keep="first")
    df.to_csv(path, index=False, encoding="utf-8-sig")
    return len(df)


def run(max_tweets=100, source="mentions"):
    if source == "replied":
        # Merged into the existing file and saved after every page, so nothing is lost if credit runs out
        tweets = fetch_replied_complaints(max_tweets=max_tweets, on_page=merge_tweets)
        total = merge_tweets(tweets)
        print(f"أُضيفت {len(tweets)} شكوى — الإجمالي في {config.TWEETS_CSV}: {total}")
        return config.TWEETS_CSV

    tweets = fetch_complaints(max_tweets=max_tweets)
    if not tweets:
        raise RuntimeError("لم تُرجع X أي ردود خلال آخر 7 أيام — لم يُستبدل الملف الحالي.")
    return save_tweets(tweets)


if __name__ == "__main__":
    run()
