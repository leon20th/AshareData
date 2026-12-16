"""Fit time-sliced TF-IDF + calibrated local linear heads from verified label batches."""

import json
import sqlite3

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import classification_report
from sklearn.svm import LinearSVC

from AshareData.datautils.event_model import CATEGORIES, OUT, TONES, VERSION, vectorizer


def train(rows, year):
    train_set = [r for r in rows if int(r["day"][:4]) <= year]
    test = [r for r in rows if r["split"] == "test"]
    vector = vectorizer(min_df=2, max_features=60000)
    x = vector.fit_transform([r["text"] for r in train_set])
    w, b = [], []
    metrics = {"year": year, "train": len(train_set), "test": len(test)}
    for i, names in enumerate((CATEGORIES, TONES)):
        y = np.array([int(r["label"][i]) for r in train_set])
        head = CalibratedClassifierCV(LinearSVC(C=2, random_state=42), cv=3, ensemble=False)
        head.fit(x, y)
        cal = head.calibrated_classifiers_[0]
        assert len(cal.calibrators) == len(names)
        for coef, intercept, c in zip(cal.estimator.coef_, cal.estimator.intercept_, cal.calibrators):
            w.append(-c.a_ * coef)
            b.append(-c.a_ * intercept - c.b_)
        if year == 2024:
            xt = vector.transform([r["text"] for r in test])
            yt = [int(r["label"][i]) for r in test]
            metrics[str(i)] = classification_report(
                yt, head.predict(xt), target_names=names, output_dict=True, zero_division=0
            )
            print(classification_report(yt, head.predict(xt), target_names=names, zero_division=0))
    path = OUT / f"{VERSION}-{year}.npz"
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(
        tmp,
        terms=vector.get_feature_names_out().astype(str),
        idf=vector.idf_,
        weights=np.array(w, np.float32),
        bias=np.array(b, np.float32),
        year=year,
    )
    tmp.replace(path)
    path.with_suffix(".json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2))
    print(year, len(train_set), len(test), flush=True)


def train_dense(rows):
    import torch
    from sentence_transformers import SentenceTransformer
    from sklearn.linear_model import LogisticRegression

    from AshareData.datautils.event_model import load
    from AshareData.paths import FIN_RETRIEVER_DIR

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = SentenceTransformer(FIN_RETRIEVER_DIR, device=device, local_files_only=True)
    if device == "cuda":
        model.half()
    texts = [r["text"] for r in rows]
    x = model.encode(texts, batch_size=96, normalize_embeddings=True, show_progress_bar=False).astype(
        "float32"
    )
    test = np.array([r["split"] == "test" for r in rows])
    sparse = load().predict([r["text"] for r in rows if r["split"] == "test"])
    metrics = {}
    weights, bias = [], []
    for i, names in enumerate((CATEGORIES, TONES)):
        y = np.array([int(r["label"][i]) for r in rows])
        head = LogisticRegression(C=10, max_iter=300).fit(x[~test], y[~test])
        weights.extend(head.coef_)
        bias.extend(head.intercept_)
        pred = (sparse[i] + head.predict_proba(x[test])) / 2
        metrics[str(i)] = classification_report(
            y[test], pred.argmax(1), target_names=names, output_dict=True
        )
        for t in (0.60, 0.80, 0.85):
            mask = pred.max(1) >= t
            print(i, t, mask.sum(), (pred.argmax(1)[mask] == y[test][mask]).mean())
    path = OUT / f"{VERSION}-dense.npz"
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, weights=np.array(weights, np.float32), bias=np.array(bias, np.float32))
    tmp.replace(path)
    path.with_suffix(".json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    from event_label import LEDGER, prepare

    db = sqlite3.connect(LEDGER)
    samples = [json.loads(s) for s in (OUT / "samples.jsonl").read_text().splitlines()]
    rows = []
    for i in range(0, len(samples), 16):
        batch = samples[i : i + 16]
        digest, _ = prepare(batch)
        result = db.execute(
            "select labels from calls where digest=? and labels is not null", (digest,)
        ).fetchone()
        if result:
            labels = json.loads(result[0])
            for r, (text, label) in zip(batch, labels, strict=True):
                assert r["text"] == text
                rows.append(dict(r, label=label))
    if len(rows) < 0.95 * len(samples):
        raise SystemExit("Too few valid batches")
    import sys

    if "--dense" in sys.argv:
        train_dense(rows)
    else:
        for year in range(2020, 2025):
            train(rows, year)
