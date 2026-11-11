from functools import lru_cache
from pathlib import Path
from threading import Lock

import numpy as np

MODEL_ID = "intfloat/multilingual-e5-large"
REVISION = "3d7cfbdacd47fdda877c5cd8a79fbcc4f2a574f3"
EMBEDDING_DIM = 1024
_LOAD_LOCK = Lock()


@lru_cache(maxsize=1)
def _encoder():
    import onnxruntime as ort
    from huggingface_hub import snapshot_download, try_to_load_from_cache
    from tokenizers import Tokenizer

    files = ["onnx/model.onnx", "onnx/model.onnx_data", "tokenizer.json"]
    cached = [try_to_load_from_cache(MODEL_ID, name, revision=REVISION) for name in files]
    if all(isinstance(path, str) and Path(path).is_file() for path in cached):
        folder = Path(cached[-1]).parent
    else:
        folder = Path(snapshot_download(MODEL_ID, revision=REVISION, allow_patterns=files))
    tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
    tokenizer.enable_truncation(max_length=512)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    session = ort.InferenceSession(
        str(folder / "onnx/model.onnx"),
        sess_options=options,
        providers=["CPUExecutionProvider"],
    )
    return tokenizer, session


def encode(texts):
    with _LOAD_LOCK:
        tokenizer, session = _encoder()
    tokens = tokenizer.encode_batch(["query: " + text for text in texts])
    order = sorted(range(len(tokens)), key=lambda i: len(tokens[i].ids))
    names = [item.name for item in session.get_inputs()]
    vectors = np.empty((len(tokens), EMBEDDING_DIM), dtype=np.float32)
    batch_size = 4
    for start in range(0, len(order), batch_size):
        indexes = order[start:start + batch_size]
        batch = [tokens[i].ids for i in indexes]
        ids = np.full((len(batch), max(map(len, batch))), 1, dtype=np.int64)
        mask = np.zeros_like(ids)
        for row, token_ids in enumerate(batch):
            ids[row, :len(token_ids)] = token_ids
            mask[row, :len(token_ids)] = 1
        inputs = {"input_ids": ids, "attention_mask": mask, "token_type_ids": np.zeros_like(ids)}
        hidden = session.run(["last_hidden_state"], {name: inputs[name] for name in names})[0]
        pooled = (hidden * mask[:, :, None]).sum(axis=1) / mask.sum(axis=1, keepdims=True)
        vectors[indexes] = pooled / np.linalg.norm(pooled, axis=1, keepdims=True)
    return vectors
