"""Deduplicate a batch of local reports. Only stock-independent fusion outputs are shared."""
import hashlib
import json
import sqlite3
import threading
from pathlib import Path

_lock = threading.Lock()


def predict_batch(texts, *, cache_write=True):
    with _lock:
        engine, events = infer(list(dict.fromkeys(texts)), cache_write=cache_write)
    return engine, [events[t].copy() for t in texts]


def _namespace():
    from AshareData.paths import FIN_RETRIEVER_DIR
    from . import event_model as model

    encoder = Path(FIN_RETRIEVER_DIR)
    if not encoder.is_dir():
        raise FileNotFoundError(encoder)
    paths = [Path(__file__), Path(model.__file__), *(model.OUT / f"{model.VERSION}-{suffix}.npz"
             for suffix in ("2024", "impact", "dense"))]
    paths.extend(sorted(p for p in encoder.rglob("*") if p.is_file() and ".cache" not in p.parts))
    stamps = [(str(p), p.stat().st_size, p.stat().st_mtime_ns) for p in paths]
    return hashlib.sha256(repr(stamps).encode()).digest()


def infer(texts, *, cache_write=True):
    from . import event_model as model

    fusion = model.VERSION + "-fusion"
    db = None
    events = {}
    try:
        try:
            prefix = _namespace()
            keys = {t: hashlib.sha256(prefix + t.encode()).digest() for t in texts}
            path = model.OUT / "fusion_cache.sqlite"
            if cache_write:
                db = sqlite3.connect(path, timeout=.5)
                db.execute("PRAGMA journal_mode=WAL")
                db.execute("CREATE TABLE IF NOT EXISTS events(k BLOB PRIMARY KEY, value TEXT) WITHOUT ROWID")
            else:
                db = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True, timeout=.5)
            for t, key in keys.items():
                hit = db.execute("SELECT value FROM events WHERE k=?", (key,)).fetchone()
                if hit:
                    event = json.loads(hit[0])
                    if isinstance(event, dict) and {"kind", "tone", "confidence", "direction_score"} <= event.keys():
                        events[t] = event
        except (OSError, sqlite3.Error, ValueError):
            if db is not None:
                db.close()
                db = None
            events.clear()
        missing = [t for t in texts if t not in events]
        if not missing:
            return fusion, events
        rows = [{} for _ in missing]
        engine = model._predict(rows, missing, True)
        if engine != fusion and events:
            # Never label a mixture of sparse and fused results as one engine.
            rows = [{} for _ in texts]
            engine = model._predict(rows, texts, True)
            return engine, dict(zip(texts, (r["event"] for r in rows)))
        events.update((t, r["event"]) for t, r in zip(missing, rows))
        if cache_write and db is not None and engine == fusion:
            try:
                with db:
                    db.executemany("INSERT OR IGNORE INTO events VALUES (?,?)",
                                   ((keys[t], json.dumps(events[t])) for t in missing))
            except sqlite3.Error:
                pass
        return engine, events
    finally:
        if db is not None:
            db.close()
