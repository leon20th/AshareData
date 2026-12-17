"""Local checkpoints. Only publish after successful writes. Never cache failed steps."""
import hashlib
import json
import os
import time
from pathlib import Path

from AshareData.paths import BUILT_DATA_DIR, META_DIR

HERE = Path(__file__).parent


def stamp(path):
    try:
        st = os.stat(path)
        return [st.st_size, st.st_mtime_ns, st.st_ctime_ns, st.st_ino]
    except FileNotFoundError:
        return None


def snapshot(paths):
    h = hashlib.sha256()
    for p in sorted(map(str, paths)):
        h.update(repr((p, stamp(p))).encode())
    return h.hexdigest()


def base_version():
    return snapshot([*(HERE / name for name in ('build_all_feature.py', 'feature_calc.py',
                      'feature_utils.py', 'c1430_features.py', 'update_c1430.py',
                      'model_ready.py', 'build_cache.py')),
                     *Path(META_DIR).glob('*.json'), *(HERE.parents[2] / 'utils').rglob('*.py')])


def version():
    return snapshot([*HERE.rglob('*.py'), *Path(META_DIR).glob('*.json'),
                     *(HERE.parents[2] / 'utils').rglob('*.py')])


def load(path):
    try:
        return json.loads(Path(path).read_bytes())
    except (OSError, ValueError):
        return {}


def save(path, state):
    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(state))
    tmp.replace(path)


def timed(fn, *args, **kwargs):
    start = time.monotonic()
    status = 'failed'
    try:
        result = fn(*args, **kwargs)
        status = 'ok'
        return result
    finally:
        line = (f'{time.strftime("%F %T")} {fn.__module__}.{fn.__name__} '
                f'{status} {time.monotonic()-start:.2f}s')
        print('[timing]', line, flush=True)
        with (Path(BUILT_DATA_DIR) / 'feature_timing.log').open('a') as f:
            print(line, file=f)


def content(paths):
    """Small derived files can be rewritten byte-identically on every refresh."""
    h = hashlib.sha256()
    for path in sorted(map(Path, paths)):
        h.update(str(path).encode())
        if path.exists():
            with path.open('rb') as f:
                for block in iter(lambda: f.read(1024 * 1024), b''):
                    h.update(block)
    return h.hexdigest()


def cached(name, inputs, outputs, fn, *, force=False):
    """Cache side effects only. Validate source and published files, including deletions."""
    checkpoint = Path(BUILT_DATA_DIR, '.daily', name + '.json')
    key = [version(), inputs]
    def published():
        paths = list(outputs())
        if not paths or not all(Path(p).is_file() for p in paths):
            return None
        return snapshot(paths)
    old = load(checkpoint)
    if not force and old.get('key') == key and old.get('output') and old['output'] == published():
        print(f'[{name}] 输入和产物未变，复用')
        return
    # Invalidate before publishing. A failed writer may have replaced only a subset.
    checkpoint.unlink(missing_ok=True)
    timed(fn)
    output = published()
    if output:
        save(checkpoint, dict(key=key, output=output))


def derived(name, fn, force=False):
    from AshareData.paths import DAILY_KLINE_TS_DIR, SCRAP_DATA_DIR, FIN_RETRIEVER_DIR
    from .model_ready import LOADER_NPY_DIR, ANN_DIR
    daily, src = Path(DAILY_KLINE_TS_DIR), Path(SCRAP_DATA_DIR)
    misc, loader = Path(BUILT_DATA_DIR, 'misc'), Path(LOADER_NPY_DIR)
    def table(key):
        return [loader / key / f for f in ('meta.json', 'keys.npy', 'vals.npy')]
    if name == 'vp15':
        inputs = snapshot(daily.glob('*.csv'))
        files = [misc/'vp15_rank.parquet', *table('vp15')]
    elif name == 'market':
        from .feature_calc import KLINE_DIRS
        inputs = snapshot([*Path(KLINE_DIRS['daily']).glob('*.csv'), misc/'updown_limit.parquet'])
        files = table('market')
    elif name == 'pct_rank':
        inputs = snapshot([Path(BUILT_DATA_DIR, 'base_feature/daily_state.json')])
        files = table('pct_rank')
    elif name == 'traits':
        inputs = snapshot([Path(BUILT_DATA_DIR, 'base_feature/daily_state.json'),
                           misc/'updown_limit.parquet', *table('market')])
        files = table('traits')
    elif name == 'ann':
        inputs = snapshot([*(src/'cninfo/stock').glob('*.json'),
                           *Path(FIN_RETRIEVER_DIR).glob('*')])
        files = [Path(ANN_DIR, p) for p in ('ann_index.npy','ann_emb.f16.npy','ann_emb_raw.f16.npy',
                 'ann_mean.npy','ann_std.npy','ann_title_index.txt','ann_title_emb.f16.npy')]
    elif name == 'news':
        inputs = [time.strftime('%Y%m%d'), snapshot(src.glob('news_*/*.json')),
                  content(misc.glob('kpl_theme_*.parquet'))]
        files = [misc/'news_features.parquet']
    elif name == 'waves':
        from .theme_wave_build import OUT
        out = Path(OUT)
        inputs = [snapshot([*daily.glob('*.csv'), daily/'_aux/free_float.parquet']),
                  content([misc/'updown_limit.parquet', misc/'kpl_events.parquet',
                           misc/'nontheme_list.json', *misc.glob('kpl_theme_*.parquet')])]
        def wave_outputs():
            paths = [out/(stem+'.parquet') for stem in (
                'first_date','stock_day_channel','stock_day_event','theme_state_causal',
                'stock_theme_pos','theme_waves','wave_state','theme_amt_share')]
            meta = out/'v2_daily/current.json'
            paths += [out/'theme_wave_build_meta.json', meta]
            folder = load(meta).get('path')
            if folder:
                paths.extend(Path(folder).glob('*.parquet'))
                paths += [Path(folder, 'state.parquet'), Path(folder, 'amount.parquet')]
            return paths
        return cached(name, inputs, wave_outputs, fn, force=force)
    else:
        raise ValueError(name)
    cached(name, inputs, lambda: files, fn, force=force)
