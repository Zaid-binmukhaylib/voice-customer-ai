import argparse
import sys
import time

import config

DEFAULT_STAGES = ["prepare", "classify", "analyze", "report"]
ALL_STAGES = ["fetch"] + DEFAULT_STAGES


def _fetch(args):
    from services import twitter_service

    twitter_service.run(max_tweets=args.max_tweets, source=args.source)


def _prepare(args):
    import prepare_data

    prepare_data.run()


def _classify(args):
    import pipeline

    pipeline.run(limit=args.limit, resume=not args.no_resume)


def _analyze(args):
    import analytics

    analytics.run()


def _report(args):
    import report

    report.run()


STAGES = {
    "fetch": ("جلب الشكاوى من X API", _fetch),
    "prepare": ("تنظيف النصوص", _prepare),
    "classify": ("تصنيف وتوجيه (Prompt 1 + 2)", _classify),
    "analyze": ("حساب الإحصاءات", _analyze),
    "report": ("التقرير التنفيذي (Prompt 3)", _report),
}


def _check_inputs(stages):
    if "prepare" in stages or ("classify" in stages and "fetch" not in stages):
        if not config.TWEETS_CSV.exists():
            sys.exit(
                f"لا يوجد {config.TWEETS_CSV}\n"
                "شغّل مع الجلب: python main.py --stages fetch,prepare,classify,analyze,report"
            )

    results = config.BASE_DIR / "output" / "results.csv"
    if ("analyze" in stages or "report" in stages) and "classify" not in stages:
        if not results.exists():
            sys.exit(f"لا يوجد {results}\nشغّل مرحلة classify أولًا.")


def main():
    parser = argparse.ArgumentParser(description="سلسلة تحليل شكاوى صندوق التنمية العقارية")
    parser.add_argument(
        "--stages",
        default=",".join(DEFAULT_STAGES),
        help=f"مراحل مفصولة بفواصل. المتاح: {','.join(ALL_STAGES)}",
    )
    parser.add_argument("--max-tweets", type=int, default=100, help="سقف الشكاوى عند الجلب")
    parser.add_argument(
        "--source",
        choices=["mentions", "replied"],
        default="mentions",
        help="mentions: منشن آخر 7 أيام (يستبدل الملف) — replied: ما رد عليه الحساب (يُدمج مع الملف)",
    )
    parser.add_argument("--limit", type=int, default=None, help="سقف الشكاوى عند التصنيف")
    parser.add_argument(
        "--no-resume", action="store_true", help="أعد تصنيف كل شيء بدل الاستئناف"
    )
    args = parser.parse_args()

    stages = [s.strip() for s in args.stages.split(",") if s.strip()]
    unknown = [s for s in stages if s not in STAGES]
    if unknown:
        sys.exit(f"مراحل غير معروفة: {unknown}\nالمتاح: {', '.join(ALL_STAGES)}")

    stages = [s for s in ALL_STAGES if s in stages]
    _check_inputs(stages)

    print("=" * 70)
    print("المراحل المطلوبة:")
    for s in stages:
        print(f"   • {s:<9} — {STAGES[s][0]}")
    print("=" * 70)

    started = time.time()
    for i, name in enumerate(stages, 1):
        label, func = STAGES[name]
        print()
        print(f"[{i}/{len(stages)}] {name} — {label}")
        print("-" * 70)
        t0 = time.time()
        try:
            func(args)
        except Exception as exc:
            print()
            print(f"فشلت المرحلة {name}: {exc}")
            print("توقفت السلسلة. المراحل التالية لم تُنفَّذ.")
            raise SystemExit(1)
        print(f"  {name}: {time.time() - t0:.1f} ثانية")

    print()
    print("=" * 70)
    print(f"اكتملت السلسلة في {time.time() - started:.1f} ثانية")
    print("=" * 70)


if __name__ == "__main__":
    main()
