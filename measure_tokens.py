"""Measure server-reported token usage for one project prompt or all four."""

import argparse
import csv
import json
import time
from datetime import datetime, timezone

from openai import OpenAI

import config


PROMPTS = {
    "1": ("تصنيف التغريدة", "prompt_1_classify.txt"),
    "2": ("تحديد الإدارة", "prompt_2_rootcause.txt"),
    "3": ("التقرير التنفيذي", "prompt_3_executive_report.txt"),
    "eval": ("تقييم التصنيف", "prompt_eval_3class.txt"),
}


def inputs(stage, row_id):
    label, filename = PROMPTS[stage]
    system = (config.BASE_DIR / "prompts" / filename).read_text(encoding="utf-8")
    system += "\n\n/no_think"
    if stage == "3":
        import analytics

        return label, system, analytics.as_text(analytics.compute()), None

    with (config.BASE_DIR / "output" / "results.csv").open(
        encoding="utf-8-sig", newline=""
    ) as handle:
        rows = list(csv.DictReader(handle))
    if row_id:
        rows = [r for r in rows if r["id"] == row_id]
    else:
        rows = [
            r for r in rows
            if not r.get("error")
            and r.get("responsible_entity") == "صندوق التنمية العقارية"
        ]
    if not rows:
        raise ValueError("لم أجد تغريدة مناسبة في output/results.csv")
    row = min(rows, key=lambda r: abs(len(r["clean_text"]) - 150))
    if stage == "2":
        if row["responsible_entity"] != "صندوق التنمية العقارية":
            raise ValueError("برومت تحديد الإدارة يحتاج شكوى منسوبة للصندوق")
        user = (
            f"Complaint:\n{row['clean_text']}\n\n"
            f"complaint_type: {row['complaint_type']}\n"
            f"responsible_entity: {row['responsible_entity']}"
        )
    else:
        user = row["clean_text"]
    return label, system, user, row["id"]


def main():
    parser = argparse.ArgumentParser(description="قياس التوكنز الفعلية من السيرفر")
    parser.add_argument("--prompt", required=True, choices=[*PROMPTS, "all"])
    parser.add_argument("--row-id", help="معرّف تغريدة محددة من النتائج المحفوظة")
    parser.add_argument("--preview", action="store_true", help="عرض المدخلات دون إرسال طلب")
    args = parser.parse_args()
    stages = list(PROMPTS) if args.prompt == "all" else [args.prompt]
    # Prepare every input before sending any request.
    jobs = [(stage, inputs(stage, args.row_id)) for stage in stages]
    print(f"النموذج: {config.LLM_MODEL}")
    print(f"السيرفر: {config.LLM_BASE_URL}")
    if args.preview:
        for stage, (label, system, user, row_id) in jobs:
            print(f"\n{label} | معرّف التغريدة: {row_id or 'ملخص المجموعة'}")
            print(f"\nالتعليمات:\n{system}\n\nالمدخلات:\n{user}")
        print("\nمعاينة فقط: لم يُرسل أي طلب، ولم تُقَس التوكنز.")
        return
    if not config.LLM_API_KEY:
        parser.error("مفتاح LLM_API_KEY غير مضبوط في .env")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    destination = config.BASE_DIR / "outputs" / f"token_measurement_{stamp}.json"
    destination.parent.mkdir(exist_ok=True)
    records = []
    with OpenAI(
        api_key=config.LLM_API_KEY, base_url=config.LLM_BASE_URL,
        timeout=180, max_retries=0,
    ) as client:
        for stage, (label, system, user, row_id) in jobs:
            print(f"\nجاري قياس: {label} ...", flush=True)
            started = time.perf_counter()
            record = {"prompt": stage, "label": label, "sample_id": row_id}
            try:
                usage = None
                with client.chat.completions.create(
                    model=config.LLM_MODEL,
                    messages=[
                        {"role": "system", "content": system},
                        {"role": "user", "content": user},
                    ],
                    temperature=0, stream=True,
                    stream_options={"include_usage": True},
                ) as stream:
                    for chunk in stream:
                        if chunk.id:
                            record["request_id"] = chunk.id
                        if (chunk.model_extra or {}).get("provider"):
                            record["provider"] = chunk.model_extra["provider"]
                        if chunk.usage is not None:
                            usage = chunk.usage.model_dump()
                        for choice in chunk.choices:
                            if choice.finish_reason:
                                record["finish_reason"] = choice.finish_reason
                record["usage"] = usage
                if usage is None:
                    print("السيرفر لم يُرجع usage؛ لا يمكن تأكيد العدد الفعلي.")
                else:
                    print(f"الإدخال: {usage.get('prompt_tokens')}")
                    print(f"الإخراج: {usage.get('completion_tokens')}")
                    print(f"الإجمالي: {usage.get('total_tokens')}")
            except Exception as exc:
                record["error_type"] = type(exc).__name__
                record["status_code"] = getattr(exc, "status_code", None)
                print(f"تعذر القياس: {record['error_type']} | {record['status_code']}")
            record["seconds"] = round(time.perf_counter() - started, 2)
            records.append(record)
            destination.write_text(json.dumps({
                "measured_at_utc": stamp,
                "model": config.LLM_MODEL,
                "base_url": config.LLM_BASE_URL,
                "scope": "one fresh request per selected prompt; no correction retries",
                "requests": records,
            }, ensure_ascii=False, indent=2), encoding="utf-8")
            if "error_type" in record:
                break
    print(f"\nحُفظ القياس: {destination}")


if __name__ == "__main__":
    main()
