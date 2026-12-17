"""巨潮公告标题嵌入 → 格子级 768 维表（index + npy），模型原样读。

产物（`built_data/`，给模型/下游用的只有这三个文件，同批原子生成）
  ann_index.npy      (n,) int64，升序格子键 = trade_date_idx * 100000 + code_idx
  ann_emb.f16.npy    (n, 768) fp16，格子内「归零」标题嵌入的均值，**按列除以 std**
  ann_emb_raw.f16.npy (n, 768) fp16，同上均值**不除 std**（ann_rawln=1 模型/c1430 口径）
                     —— 2026-12-02 起挂进主流程同批生成（此前独立跑曾落后主表 2,955 行）

不做的事（重要）：**不做 PCA / 不降维 / 不并进 event_feat / 不加 loader 列组**。
768 维原样交给模型，后续投影、池化、门控都在模型内部做
（模型侧按 key = trade_date_idx * 100000 + code_idx 查表，见 model_v24.set_ann_table）。

口径（与实验线 business_tmp_files/cninfo_*/build_cell_text768.py 的 cell_v3 逐位一致，勿改）
- 只保留 announcementTime 时刻**恰为 00:00:00** 的「归零」条目；带时刻的那群已证是不同分布。
- 键锚定：k = bisect_left(TD, 归零日) − 1。该公告在**样本日（= k）**收盘后、次日开盘前发布
  ⇒ 用 k 当样本日**无前视**，且与模型 batch 里的 trade_date_idx 同一坐标系。
- 格子值 = 该格内标题嵌入（Fin-Retriever 768，L2 归一化）的**均值**；随后**按列除以该列 std**
  （**不中心化**——实验线 build_cell_text768.py 就是 `mean / std`，保持逐位一致）。
  标题**不 strip**，与实验线逐位对齐。

增量缓存（另两个文件，只为避免重复编码 1.9M 标题的 ~1h；不是给模型读的）
  ann_title_index.txt     唯一标题清单（行号 == 矩阵行号）
  ann_title_emb.f16.npy   (n, 768) fp16 标题嵌入，mmap 随机访问
  为何不是 parquet：全量 1.9M×768 = 2.8GB，而池化要按下标**随机取行**（行序=格子分组序
  ≠ 标题序）⇒ 必须能 mmap；parquet 要么整块进 heap，要么烧 IO。

用法
  python -m AshareData.datautils.dataloaders.feature_build.ann_emb              # 全量
  python -m AshareData.datautils.dataloaders.feature_build.ann_emb --limit-files 20   # 冒烟
"""
from __future__ import annotations

import bisect
import hashlib
from pathlib import Path
from AshareData.datautils.dataloaders.feature_build import build_cache as cache
import glob
import json
import os
import time
from datetime import datetime, timedelta, timezone

import numpy as np

from AshareData.paths import FIN_RETRIEVER_DIR, SCRAP_DATA_DIR
from AshareData.utils.exchanges_utils.a_open import get_trade_date_list
from AshareData.utils.exchanges_utils.stock_utils import get_code_list
from AshareData.datautils.dataloaders.feature_build.model_ready import ANN_DIR

DIM = 768
KEY_MUL = 100000
CHUNK = 20_000
TZ = timezone(timedelta(hours=8))

STOCK_DIR = f'{SCRAP_DATA_DIR}/cninfo/stock'

# ---- 产物（模型读这三个，index/emb/raw 同批原子生成）----
ANN_INDEX = f'{ANN_DIR}/ann_index.npy'
ANN_EMB = f'{ANN_DIR}/ann_emb.f16.npy'
ANN_EMB_RAW = f'{ANN_DIR}/ann_emb_raw.f16.npy'   # raw=均值不除 std（ann_rawln=1/c1430 口径）

# ---- 增量缓存（构建用）----
TITLE_INDEX = f'{ANN_DIR}/ann_title_index.txt'
TITLE_MAT = f'{ANN_DIR}/ann_title_emb.f16.npy'

# ---- 临时文件 ----
TITLE_MAT_TMP = f'{ANN_DIR}/_ann_title_emb.tmp.npy'

MODEL_DIR = FIN_RETRIEVER_DIR


def log(m: str) -> None:
    print(f'[{time.strftime("%H:%M:%S")}] {m}', flush=True)


def _device() -> str:
    import torch
    if torch.cuda.is_available():
        free, _ = torch.cuda.mem_get_info()
        return 'cuda' if free > 2.5e9 else 'cpu'
    if torch.backends.mps.is_available():      # macOS 无 CUDA：走 MPS（实测 ~2~3x）
        return 'mps'
    return 'cpu'


# --------------------------------------------------------------------------- #
# 1) 扫原始公告 → 归零条目
# --------------------------------------------------------------------------- #
def scan_zero_anchors(limit_files: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """扫原始 JSON 取归零条目 → (keys int64, titles object)。limit_files>0 只扫前 N 个文件。"""
    ci_map = {c.split('.')[-1]: i for i, c in enumerate(get_code_list())}
    td = get_trade_date_list()
    keys, titles = [], []
    cal_id = hashlib.sha256(repr(td).encode()).hexdigest()
    folder = Path(ANN_DIR, '.anchors')
    files = sorted(glob.glob(f'{STOCK_DIR}/*.json'))
    if limit_files > 0:
        files = files[:limit_files]
    n_all = n_timed = n_empty = n_bad = n_skip = 0
    for nf, f in enumerate(files, 1):
        ci = ci_map.get(os.path.basename(f)[:-5])
        if ci is None:
            n_skip += 1
            continue
        dest = folder / Path(f).name
        token = [cache.stamp(__file__), f, cache.stamp(f), ci, cal_id]
        old = cache.load(dest)
        if old.get('token') == token:
            keys.extend(old['keys'])
            titles.extend(old['titles'])
            n_all += old['counts'][0]
            n_timed += old['counts'][1]
            n_bad += old['counts'][2]
            n_empty += old['counts'][3]
            continue
        begin = len(keys)
        before = (n_all, n_timed, n_bad, n_empty)
        with open(f, encoding='utf-8') as fh:
            rows = json.load(fh)
        for r in rows:
            ts = r.get('announcementTime')
            if not ts:
                continue
            n_all += 1
            dt = datetime.fromtimestamp(int(ts) / 1000, TZ)
            if not (dt.hour == 0 and dt.minute == 0 and dt.second == 0):
                n_timed += 1
                continue
            k = bisect.bisect_left(td, dt.strftime('%Y%m%d'))
            if k <= 0 or k >= len(td):
                n_bad += 1
                continue
            k -= 1                      # 键里的 trade_date_idx = 样本日（见模块头「键锚定」）
            t = r.get('announcementTitle') or ''      # 不 strip：与实验线逐位对齐
            if not t:
                n_empty += 1
                continue
            keys.append(k * KEY_MUL + ci)
            titles.append(t)
        counts = [a-b for a,b in zip((n_all, n_timed, n_bad, n_empty), before)]
        cache.save(dest, dict(token=token, keys=keys[begin:], titles=titles[begin:], counts=counts))
    log(f'扫描 {len(files)} 个文件：条目 {n_all:,d} 保留 {len(keys):,d} '
        f'剔除(带时刻) {n_timed:,d} 空标题 {n_empty:,d} 越界 {n_bad} 代码不在网格 {n_skip}')
    return np.asarray(keys, np.int64), np.asarray(titles, object)


# --------------------------------------------------------------------------- #
# 2) 标题级嵌入（增量缓存）
# --------------------------------------------------------------------------- #
def _title_index() -> dict:
    """{title: 行号}；行号与 ann_title_emb.f16.npy 行一致。"""
    if not os.path.exists(TITLE_INDEX):
        return {}
    with open(TITLE_INDEX, encoding='utf-8') as f:
        return {ln.rstrip('\n'): i for i, ln in enumerate(f)}


def build_title_emb(titles: np.ndarray, batch: int = 512, have=None) -> dict:
    """只对新标题编码 → 追加缓存；返回 {title: 行号}。"""
    if have is None:
        have = _title_index()
    todo = sorted({t for t in titles.tolist() if t not in have})
    if not todo:
        return have
    from sentence_transformers import SentenceTransformer
    dev = _device()
    t0 = time.time()
    model = SentenceTransformer(MODEL_DIR, device=dev)
    if dev == 'cuda':
        model.half()
    v = model.encode(todo, batch_size=batch, show_progress_bar=False,
                     normalize_embeddings=True, convert_to_numpy=True).astype(np.float16)
    # 追加 = 写新文件（拷旧块 + 新行）再原子替换（npy 头存 shape，无法原地长）
    old_n = len(have)
    W = np.lib.format.open_memmap(TITLE_MAT_TMP, mode='w+', dtype=np.float16,
                                  shape=(old_n + len(todo), DIM))
    if old_n:
        E = np.load(TITLE_MAT, mmap_mode='r')
        for a in range(0, old_n, CHUNK):
            b = min(a + CHUNK, old_n)
            W[a:b] = E[a:b]
    W[old_n:] = v
    W.flush()
    del W
    os.replace(TITLE_MAT_TMP, TITLE_MAT)
    with open(TITLE_INDEX, 'a', encoding='utf-8') as f:
        f.write('\n'.join(todo) + '\n')
    log(f'新编码标题 {len(todo):,d}（{dev} {time.time() - t0:.0f}s）'
        f' → 缓存共 {old_n + len(todo):,d} 行')
    have.update((title, old_n+i) for i, title in enumerate(todo))
    return have


# --------------------------------------------------------------------------- #
# 3) 格子均值 + 按列标准化 → ann_index.npy + ann_emb.f16.npy
# --------------------------------------------------------------------------- #
def build_cell_table(t2i: dict, keys: np.ndarray, titles: np.ndarray,
                     dst_index: str = ANN_INDEX, dst_emb: str = ANN_EMB,
                     dst_raw_emb: str = "") -> int:
    """格子均值 + 按列除以 std，写出 (index, npy) 两个文件。返回格子数。

    dst_* 可覆盖：`--limit-files` 冒烟会写到 `.smoke.npy`，**绝不覆盖正式表**。
    dst_emb="" ⇒ 只写 raw 变体（dst_raw_emb，均值不除 std），不动 std 表。
    """
    tmp_emb = f'{dst_emb}.tmp.npy'
    mean_tmp = f'{dst_emb}.mean.tmp.npy'
    t0 = time.time()
    E = np.load(TITLE_MAT, mmap_mode='r')          # 2.8GB 在盘上，按页随机读
    uk, inv = np.unique(keys, return_inverse=True)
    n_cell = len(uk)
    per_cell = np.bincount(inv, minlength=n_cell).astype(np.int64)
    assert (per_cell > 0).all()
    order = np.argsort(inv, kind='stable')
    starts = np.concatenate([[0], np.cumsum(per_cell)[:-1]])
    trow = np.fromiter((t2i[t] for t in titles[order].tolist()), np.int64, len(keys))
    log(f'格子 {n_cell:,d}  条目 {len(keys):,d}（{len(keys) / n_cell:.2f} 条/格）')
    del inv, order

    W = np.lib.format.open_memmap(mean_tmp, mode='w+', dtype=np.float16,
                                  shape=(n_cell, DIM))
    colsum = np.zeros(DIM, np.float64)
    colsq = np.zeros(DIM, np.float64)
    for a in range(0, n_cell, CHUNK):
        b = min(a + CHUNK, n_cell)
        cnt = per_cell[a:b]
        off = np.zeros(b - a, np.int64)
        np.cumsum(cnt[:-1], out=off[1:])
        # Rows of adjacent cells are contiguous after the stable key sort.
        g = E[trow[starts[a]:starts[b-1] + per_cell[b-1]]].astype(np.float32)
        mu_c = np.add.reduceat(g, off, axis=0) / cnt[:, None]
        colsum += mu_c.sum(0, dtype=np.float64)
        colsq += (mu_c.astype(np.float64) ** 2).sum(0)
        W[a:b] = mu_c.astype(np.float16)
        if a % (CHUNK * 10) == 0:
            log(f'  池化 {b:,d}/{n_cell:,d}  ({time.time() - t0:.0f}s)')
    W.flush()
    del E, trow, per_cell, starts

    if dst_emb:
        mu = colsum / n_cell                  # 仅用于算 std（输出不做中心化）
        sd = np.sqrt(np.maximum(colsq / n_cell - mu ** 2, 0.0))
        sd[sd < 1e-6] = 1.0
        log(f'按列 std：中位 {np.median(sd):.4f} 范围 [{sd.min():.4f}, {sd.max():.4f}]'
            f'（输出 = 均值 / std，不中心化 ⇒ 与实验线逐位一致）')

        # 单源口径（2026-12-03）：std/mean 随 raw 落盘（f64，对齐本函数 f32/f64→f64→fp16
        # 算式）；装载端 f64 除法可逐位复现烘培 z。z 表仍写出（派生件，迁移期兼容）。
        _std_path = dst_index.replace('ann_index.npy', 'ann_std.npy')
        _mean_path = dst_index.replace('ann_index.npy', 'ann_mean.npy')
        np.save(_std_path + '.tmp.npy', sd.astype(np.float64))
        os.replace(_std_path + '.tmp.npy', _std_path)
        np.save(_mean_path + '.tmp.npy', mu.astype(np.float64))
        os.replace(_mean_path + '.tmp.npy', _mean_path)

        Wr = np.load(mean_tmp, mmap_mode='r')
        out = np.lib.format.open_memmap(tmp_emb, mode='w+', dtype=np.float16,
                                        shape=(n_cell, DIM))
        for a in range(0, n_cell, CHUNK):
            b = min(a + CHUNK, n_cell)
            out[a:b] = (Wr[a:b].astype(np.float32) / sd).astype(np.float16)
        out.flush()
        del out, Wr, W
        os.replace(tmp_emb, dst_emb)                    # 原子替换
        np.save(dst_index + '.tmp.npy', uk)             # 键升序（searchsorted 前提）
        os.replace(dst_index + '.tmp.npy', dst_index)
    else:
        del W
        assert os.path.exists(dst_index), 'raw-only 构建需先有正式 index（两者共享键）'
    if dst_raw_emb:
        os.replace(mean_tmp, dst_raw_emb)               # raw 变体：均值不除 std
        log(f'raw 变体写出 {dst_raw_emb}（{os.path.getsize(dst_raw_emb) / 1e9:.2f}GB，'
            f'与 {dst_index} 共用键）')
    else:
        os.remove(mean_tmp)
    if dst_emb:
        log(f'写出 {dst_index}（{len(uk):,d} 键）+ {dst_emb}'
            f'（{os.path.getsize(dst_emb) / 1e9:.2f}GB，{time.time() - t0:.0f}s）')
    return n_cell


def update(limit_files: int = 0, force: bool = False) -> int:
    """入口：扫条目 → 增量编码标题（只编码缓存里没有的）→ 格子均值+除 std → (index, npy)。

    增量语义：标题级嵌入缓存命中则不重编码 ⇒ 日常只编码新增标题（分钟级）；
    `n_new == 0` 且产物不旧于缓存时直接跳过，秒退。返回新编码标题数。
    """
    keys, titles = scan_zero_anchors(limit_files)
    if not len(keys):
        log('无归零条目')
        return 0
    have = _title_index()
    n0 = len(have)
    t2i = build_title_emb(titles, have=have)
    n_new = len(t2i) - n0
    if limit_files > 0:
        # 冒烟：产物写 .smoke 后缀，绝不覆盖正式表
        build_cell_table(t2i, keys, titles,
                         dst_index=ANN_INDEX.replace('.npy', '.smoke.npy'),
                         dst_emb=ANN_EMB.replace('.npy', '.smoke.npy'),
                         dst_raw_emb=ANN_EMB_RAW.replace('.npy', '.smoke.npy'))
        return n_new
    stale = ((not os.path.exists(ANN_EMB))
             or os.path.getmtime(ANN_EMB) < os.path.getmtime(TITLE_MAT)
             # raw 是同批派生产物：缺失/落后于 std 表 ⇒ 整体重建（防再漂，2026-12-02）
             or (not os.path.exists(ANN_EMB_RAW))
             or os.path.getmtime(ANN_EMB_RAW) < os.path.getmtime(ANN_EMB))
    if force or n_new or stale:
        build_cell_table(t2i, keys, titles, dst_raw_emb=ANN_EMB_RAW)
    else:
        log(f'无新增标题（缓存 {n0:,d} 条）且产物不旧于缓存 ⇒ 跳过重建'
            f'；改了口径/要重算请加 --force')
    return n_new


def build_raw_only(dst_raw: str) -> int:
    """只写 raw 变体（均值不除 std）到 dst_raw，不动 std 表/index。

    标题编码走增量缓存（只编码新标题）；raw 变体与正式表共享同一 ann_index.npy。
    键集合必须与现有 index 完全一致：扫描结果按 index 最大键截断（丢弃 10-27 后
    的新公告），行数不齐（发现历史回填）则报错——绝不写出会错位的表。
    """
    if not os.path.exists(ANN_INDEX):
        raise SystemExit(f'raw-only 需要正式 index 先存在：{ANN_INDEX}')
    idx = np.load(ANN_INDEX)
    keys, titles = scan_zero_anchors(0)
    if not len(keys):
        log('无归零条目')
        return 0
    keep = keys <= int(idx[-1])
    if not keep.all():
        log(f'按 index 最大键 {int(idx[-1])} 截断：丢弃 {(~keep).sum():,d} 条新公告')
        keys, titles = keys[keep], titles[keep]
    t2i = build_title_emb(titles)
    n = build_cell_table(t2i, keys, titles, dst_emb="", dst_raw_emb=dst_raw)
    if n != len(idx):
        raise SystemExit(f'格子数不齐：raw {n:,d} vs index {len(idx):,d}'
                         f'（历史回填？需要全量重建 std+raw+index，不能只补 raw）')
    return n


if __name__ == '__main__':
    import argparse

    ap = argparse.ArgumentParser(description='巨潮公告标题嵌入 → 格子 768 维表（index + npy）')
    ap.add_argument('--limit-files', type=int, default=0,
                    help='只扫前 N 个公告 JSON（冒烟；产物写 .smoke.npy，不动正式表）')
    ap.add_argument('--force', action='store_true', help='无视新鲜度判断，强制重建格子表')
    ap.add_argument('--raw-only', type=str, default='',
                    help='只写 raw 变体（均值不除 std）到该路径；不动 std 表')
    a = ap.parse_args()
    if a.raw_only:
        build_raw_only(a.raw_only)
    else:
        update(limit_files=a.limit_files, force=a.force)
