"""Local financial text classifier. Model files contain arrays, never pickle."""

import re
import threading
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.special import expit

OUT = Path(__file__).resolve().parents[1] / "dataset/built_data/event_text"
CATEGORIES = (
    "法律监管",
    "经营危机",
    "澄清解除",
    "业绩恶化",
    "业绩改善",
    "业务进展",
    "资本运作",
    "行业政策",
    "一般",
)
TONES = ("偏负面", "中性", "偏正面")
VERSION = "event-v1"
PREFIX = re.compile(r"财联社\d+月\d+日电[，,]?|【|】")
NUMBER = re.compile(r"\d+(?:\.\d+)?")


def normalize(t):
    return NUMBER.sub("0", PREFIX.sub("", " ".join(t.split())[:220])).lower()


def signature(t):
    return re.sub(r"\W", "", PREFIX.sub("", t))[:90]


def vectorizer(**kw):
    from sklearn.feature_extraction.text import TfidfVectorizer

    return TfidfVectorizer(
        analyzer="char",
        ngram_range=(2, 3),
        sublinear_tf=True,
        preprocessor=normalize,
        dtype=np.float32,
        **kw,
    )


class EventModel:
    def __init__(self, path):
        with np.load(path, allow_pickle=False) as f:
            self.vector = vectorizer(vocabulary=f["terms"].tolist())
            self.vector.idf_ = f["idf"]
            self.weights = f["weights"]
            self.bias = f["bias"]
            self.cutoff = int(f["year"])

    def predict(self, texts):
        x = self.vector.transform(texts)
        p = expit(x @ self.weights.T + self.bias)
        return tuple(a / a.sum(1, keepdims=True) for a in (p[:, :9], p[:, 9:]))


@lru_cache(maxsize=2)
def load(year=2024):
    return EventModel(OUT / f"{VERSION}-{year}.npz")


_encoder_lock = threading.Lock()


@lru_cache(maxsize=1)
def _impact_head():
    try:
        with np.load(OUT / f"{VERSION}-impact.npz", allow_pickle=False) as data:
            return data["coef"], float(data["bias"])
    except (OSError, ValueError, KeyError):
        return None


def classify(rows, *, semantic=False, cache_write=True):
    if not rows:
        return
    texts = []
    for row in rows:
        title, body = row.get("title", ""), row.get("text", "")
        texts.append(body if title in body[:120] else title + " " + body[:220])
    texts = [" ".join(t.split())[:220] for t in texts]
    if semantic:
        from .event_batch import predict_batch

        engine, events = predict_batch(texts, cache_write=cache_write)
        for row, event in zip(rows, events):
            row["event"] = event
        return engine
    return _predict(rows, texts, False)


def _predict(rows, texts, semantic):
    model = load()
    cats, tones = model.predict(texts)
    engine = VERSION + "-sparse"
    if semantic:
        try:
            with _encoder_lock:
                head = semantic_head()
                if head is not None:
                    c, t = head.predict(texts)
                    cats, tones = (cats + c) / 2, (tones + t) / 2
                    engine = VERSION + "-fusion"
        except (ImportError, OSError, RuntimeError, ValueError):
            pass  # No cloud fallback. The caller records the effective engine.

    impact = _impact_head() if semantic and hasattr(model, "vector") else None
    intensity = (model.vector.transform(texts) @ impact[0] + impact[1]) if impact else [None]*len(rows)
    for row, cat, tone, magnitude in zip(rows, cats, tones, intensity):
        kind = CATEGORIES[cat.argmax()]
        direction = TONES[tone.argmax()] if tone.max() >= 0.65 else "待判断"
        if kind == "澄清解除":
            kind, direction = "澄清或回应", "待核实"
        row["event"] = dict(
            kind=kind,
            confidence=round(float(cat.max()), 3),
            tone=direction,
            direction_score=round(float(tone.max()), 3),
        )
        if magnitude is not None:
            row["event"]["intensity"] = round(float(np.clip(magnitude, 0, 4)), 2)
    return engine


class SemanticHead:
    """One encoder per process, bounded cache of predictions for overlapping reports."""

    def __init__(self):
        from collections import OrderedDict

        import torch

        from AshareData.paths import FIN_RETRIEVER_DIR

        if not Path(FIN_RETRIEVER_DIR).is_dir() or not torch.cuda.is_available():
            raise OSError("local GPU encoder unavailable")
        free, index = max((torch.cuda.mem_get_info(i)[0], i) for i in range(torch.cuda.device_count()))
        if free < 2.5e9:
            raise RuntimeError("low GPU memory")
        from sentence_transformers import SentenceTransformer

        with np.load(OUT / f"{VERSION}-dense.npz", allow_pickle=False) as head:
            self.weights = head["weights"]
            self.bias = head["bias"]
        self.encoder = SentenceTransformer(
            FIN_RETRIEVER_DIR, device=f"cuda:{index}", local_files_only=True
        ).half()
        self.cache = OrderedDict()
        self.batch_size = 128

    def predict(self, texts):
        from scipy.special import softmax

        missing = list(dict.fromkeys(t for t in texts if t not in self.cache))
        if missing:
            import torch

            while True:
                try:
                    emb = self.encoder.encode(
                        missing, batch_size=self.batch_size, normalize_embeddings=True,
                        show_progress_bar=False
                    ).astype("float32")
                    break
                except torch.cuda.OutOfMemoryError:
                    if self.batch_size <= 16:
                        raise
                    self.batch_size //= 2
                torch.cuda.empty_cache()
            self.cache.update(zip(missing, emb @ self.weights.T + self.bias))
        logits = np.stack([self.cache[t] for t in texts])
        for t in texts:
            self.cache.move_to_end(t)
        while len(self.cache) > 8192:
            self.cache.popitem(last=False)
        return softmax(logits[:, :9], axis=1), softmax(logits[:, 9:], axis=1)


@lru_cache(maxsize=1)
def semantic_head():
    try:
        return SemanticHead()
    except (ImportError, OSError, RuntimeError, ValueError, KeyError):
        return None
