from openai import OpenAI

import config


def ask(prompt):
    client = OpenAI(api_key=config.QWEN_API_KEY, base_url=config.QWEN_BASE_URL)
    # Qwen3.7-Max is streaming-only; a non-streaming call returns 400.
    stream = client.chat.completions.create(
        model=config.QWEN_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
        stream=True,
    )
    parts = []
    for chunk in stream:
        if not chunk.choices:
            continue
        delta = chunk.choices[0].delta.content
        if delta:
            parts.append(delta)
    return "".join(parts)
