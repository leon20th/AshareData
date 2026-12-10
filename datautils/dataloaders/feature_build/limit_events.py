"""涨跌停事件展示特征：updown_limit × kpl_events 同股同日 join + 涨停信息分解。

产出 built_data/misc/limit_events.parquet —— 每行 = 一个涨跌停事件（展示就绪）：
    date / code / direction（up|down）
    day_key        天级整体去重键（整段文字归一化；同文多日 → 合并展示）
    meta_chips      胶囊文案列表（几天几板/触板时刻/开板/封单/主力/换手/流通/题材）
    reason_tags     短标签列表（涨停板源 reason 拆分）
    reason_titles   长文按 '1. 2. 3.' 分解的小标题列表（两列表格左列；无长文时
                    折一条「涨/跌停原因」兑底条目）
    reason_descs    对应正文列表（两列表格右列）
    long_text       开盘啦原因长文原文（分解失败时的兜底）
    reason_text     涨停板短标签原文（无长文时的兜底）    tip_title       悬浮展示首行：涨停原因标签（如 '电子布+芯片'）
    tip_body        悬浮展示正文：'N.小标题：正文' 每条一行（序号紧贴内容，防换行孤儿）
UI（Lushan）只读不加工；涨停信息的分解/拼装逻辑集中在此。
"""
import os
import re

import numpy as np
import pandas as pd

from AshareData.paths import BUILT_DATA_DIR

UPDOWN_PARQUET = f'{BUILT_DATA_DIR}/misc/updown_limit.parquet'
KPL_EVENTS_PARQUET = f'{BUILT_DATA_DIR}/misc/kpl_events.parquet'
LIMIT_EVENTS_PARQUET = f'{BUILT_DATA_DIR}/misc/limit_events.parquet'

_REASON_TAG_SPLIT_RE = re.compile(r'\s*(?:\+|；|;|\|\|)\s*')
_REASON_ITEM_SPLIT_RE = re.compile(r'(?:^|\n)\s*\d+\s*[.、]\s*')


def _t2hm(mins) -> str:
    """开盘后交易分钟（不含午休）→ 时刻文本；nan/None → ""。"""
    if mins is None or (isinstance(mins, float) and np.isnan(mins)):
        return ''
    m = float(mins)
    t = 9 * 60 + 30 + m if m <= 120 else 13 * 60 + (m - 120)
    return f'{int(t) // 60:02d}:{int(t) % 60:02d}'


def _fmt_seal(wan) -> str:
    return '' if wan is None else (f'{wan / 1e4:.2f}亿' if wan >= 10000 else f'{wan:.0f}万')


def _meta_chips(r, k) -> list:
    """事件 meta → 胶囊文案列表（盘口 + 资金 + 题材）。"""
    up = int(r.is_limit_up) == 1
    dirw = '涨停' if up else '跌停'
    days, boards, cons = int(r.days), int(r.boards), int(r.consecutive_days)
    if days > 0 and boards > 0:
        chips = [f'{days}天{boards}板']
    elif cons > 1:
        chips = [f'连续{cons}日{dirw}']
    else:
        chips = [dirw]
    f, l = _t2hm(r.first_limit_min), _t2hm(r.last_limit_min)
    if f:
        chips.append(f'{f}首触/{l}末触' if (int(r.open_count) > 0 and l and l != f)
                     else f"{f}{'封板' if up else '触板'}")
    if int(r.open_count) > 0:
        chips.append(f'开板{int(r.open_count)}次')
    if pd.notna(r.seal_value_wan):
        seal = f'封单{_fmt_seal(float(r.seal_value_wan))}'
        if pd.notna(r.seal_pct):
            seal += f'({float(r.seal_pct):.2f}%)'
        chips.append(seal)
    if k is not None:
        if pd.notna(k.net_main):
            chips.append(f'主力{float(k.net_main) / 1e8:+.2f}亿')
        if pd.notna(k.turn_kpl):
            chips.append(f'换手{float(k.turn_kpl):.2f}%')
        if pd.notna(k.mktcap):
            chips.append(f'流通{float(k.mktcap) / 1e8:.0f}亿')
        theme = '·'.join(dict.fromkeys(
            p for p in (str(k.zs_name or ''), str(k.segment or '')) if p))
        if theme:
            chips.append(theme)
    return chips


def _split_reason_items(text: str) -> tuple:
    """长文 → (小标题列表, 正文列表)：按 'N.' 条目切分，'小标题：正文' 拆两列。"""
    body = text.split('；', 1)[1] if '；' in text else text
    titles, descs = [], []
    for part in _REASON_ITEM_SPLIT_RE.split(body):
        part = part.strip()
        if not part:
            continue
        title, sep, desc = part.partition('：')
        if not sep:
            title, sep, desc = part.partition(':')
        if sep and 0 < len(title.strip()) <= 12:
            titles.append(title.strip())
            descs.append(desc.strip())
        else:
            titles.append('')
            descs.append(part)
    return titles, descs


def _clean_text(text: str) -> str:
    """涨停原因文字清洗：换行统一 '\n'，多行折叠为单行（悬浮/表格不再隔空行）。"""
    return re.sub(r'\n{2,}', '\n', str(text).replace('\r\n', '\n').replace('\r', '\n'))


def _norm_text(text: str) -> str:
    """天级整体去重比较键：整段文字归一化（剔除全部空白、冒号统一全角）。"""
    return re.sub(r'\s+', '', str(text)).replace(':', '：')


def build_limit_events_feature(force_rebuild: bool = False) -> pd.DataFrame:
    """构建涨跌停事件展示特征（updown_limit × kpl_events join + 信息分解）。

    派生表全量重建（秒级），不做增量；UI（Lushan）只读不加工。
    """
    ud = pd.read_parquet(UPDOWN_PARQUET)
    kp = pd.read_parquet(KPL_EVENTS_PARQUET,
                         columns=['date', 'code', 'reason_txt', 'zs_name', 'segment',
                                  'net_main', 'turn_kpl', 'mktcap'])
    kmap = {(str(r.code), str(r.date)): r for r in kp.itertuples()}

    rows = []
    for r in ud.itertuples():
        k = kmap.get((str(r.code), str(r.date)))
        reason = _clean_text(str(r.reason or '')).strip()
        long_text = _clean_text(str(k.reason_txt or '')).strip() if k is not None else ''
        titles, descs = _split_reason_items(long_text) if long_text else ([], [])
        if not titles:
            dirw = '涨停' if int(r.is_limit_up) == 1 else '跌停'
            tags = [t for t in _REASON_TAG_SPLIT_RE.split(reason) if t]
            titles = [f'{dirw}原因']
            descs = [' · '.join(tags) if tags else '（无原因数据）']
        # 悬浮展示文本（展示就绪）：首行=涨停原因标签，正文=编号条目每条一行；
        # 序号紧贴内容（不加空格），避免 tk 换行把 'N.' 孤立在行首。
        if long_text:
            tip_title = long_text.split('；', 1)[0].strip() or (titles[0] if titles else '')
            tip_body = '\n'.join(f'{i}.{t}：{d}' if t else f'{i}.{d}'
                                 for i, (t, d) in enumerate(zip(titles, descs), 1))
        else:
            tip_title = titles[0] if titles else ''
            tip_body = descs[0] if descs else ''
        rows.append({
            'date': str(r.date),
            'code': str(r.code),
            'direction': 'up' if int(r.is_limit_up) == 1 else 'down',
            'meta_chips': _meta_chips(r, k),
            'reason_tags': [t for t in _REASON_TAG_SPLIT_RE.split(reason) if t],
            'reason_titles': titles,
            'reason_descs': descs,
            'day_key': _norm_text(long_text or reason),
            'long_text': long_text,
            'reason_text': reason,
            'tip_title': tip_title,
            'tip_body': tip_body,
        })
    out = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(LIMIT_EVENTS_PARQUET), exist_ok=True)
    out.to_parquet(LIMIT_EVENTS_PARQUET, index=False)
    print(f'[limit_events] {len(out)} 事件 → {LIMIT_EVENTS_PARQUET}')
    return out
