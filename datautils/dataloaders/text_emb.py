"""Read-only stock-day and document embeddings. Reopen per data-loader worker."""
import sqlite3
from pathlib import Path
import numpy as np
from AshareData.paths import BUILT_DATA_DIR

ROOT = Path(BUILT_DATA_DIR) / 'text_emb_v1'
DIM = 768
STRIDE = DIM * 2


class TextEmbeddings:
    def __init__(self, root=ROOT):
        self.root = Path(root)
        self.db = sqlite3.connect(f"file:{self.root}/index.db?mode=ro", uri=True, timeout=60)
        self.data = None
        self.cache = {}

    def preload(self, end_idx, days=30, max_mb=256):
        """Optional fixed snapshot of recent trading days. Older rows fall back to mmap."""
        self.cache.clear()
        limit = int(max_mb * 1024**2 // STRIDE)
        if limit <= 0 or days <= 0:
            return 0
        lo, hi = (int(end_idx)-days+1)*100000, (int(end_idx)+1)*100000
        rows = self.db.execute(
            'select kind,k,pos from daily where k>=? and k<? order by k desc limit ?',
            (lo, hi, limit)).fetchall()
        for i in range(0, len(rows), 2048):
            part = rows[i:i+2048]
            vectors = self._read([pos for _, _, pos in part])
            self.cache.update((pos, vec) for (_, _, pos), vec in zip(part, vectors))
        return len(self.cache)

    def _read(self, offsets):
        if self.data is None or max(offsets) >= len(self.data):
            path = self.root / 'vectors.fp16'
            self.data = np.memmap(path, dtype='<f2', mode='r',
                                  shape=(path.stat().st_size // STRIDE, DIM))
        return self.data[offsets]

    def batch(self, trade_date_idx, code_idx, kind='ann'):
        """Broadcast indices. Return FP16 vectors and document counts (zero if missing)."""
        if kind not in ('ann', 'news'):
            raise ValueError(kind)
        dates, codes = np.broadcast_arrays(trade_date_idx, code_idx)
        keys = np.where((dates >= 0) & (codes >= 0) & (codes < 100000),
                        dates.astype('int64') * 100000 + codes, -1)
        unique, inv = np.unique(keys.ravel(), return_inverse=True)
        offsets = np.zeros(len(unique), dtype='int64')
        counts = np.zeros(len(unique), dtype='int32')
        for start in range(0, len(unique), 800):
            part = unique[start:start+800].tolist()
            sql = f"select k,pos,n from daily where kind=? and k in ({','.join('?'*len(part))})"
            for key, pos, n in self.db.execute(sql, [kind, *part]):
                i = unique.searchsorted(key)
                offsets[i], counts[i] = pos, n
        out = np.zeros((len(unique), DIM), dtype='<f2')
        mask = counts > 0
        if self.cache:
            for i in np.flatnonzero(mask):
                vec = self.cache.get(offsets[i])
                if vec is not None:
                    out[i] = vec
                    mask[i] = False
        if mask.any():
            out[mask] = self._read(offsets[mask])
        return out[inv].reshape(keys.shape+(DIM,)), counts[inv].reshape(keys.shape)

    def document(self, source, doc_id, chunks=False):
        """source = ann / cls / em. Missing document returns None."""
        row = self.db.execute('select pos,n from docs where id=?', (f'{source}:{doc_id}',)).fetchone()
        if row:
            pos, n = row
            return self._read(list(range(pos, pos+n-int(n>1)))) if chunks else self._read([pos+n-1])[0]

    def close(self):
        self.cache.clear()
        self.db.close()
        self.data = None
