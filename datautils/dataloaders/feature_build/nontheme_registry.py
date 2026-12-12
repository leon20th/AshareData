# nontheme_registry —— 非题材实体剔除登记表（唯一事实源，2026-12-10）
#
# 背景：kpl 题材实体里混着"状态/风格/财报/送转"类伪题材（ST板块、次新股、超跌、
# 业绩增长…），占 27.5% 成员行，且 v1 全部 ≥60td 超长波 100% 来自它们
#（ST板块 1975td 一波到底）。剔除机制三层：
#   1) 显式名单 SEED（存量 + 改名重审）      2) 命名正则（未来变体自动剔除）
#   3) 待复核队列（正则未命中新实体默认保留，不漏真题材）
#
# 一键查询（剔了谁 / 何时 / 命中什么）：
#   python AshareData/datautils/dataloaders/feature_build/nontheme_registry.py query [关键词]
#   python AshareData/datautils/dataloaders/feature_build/nontheme_registry.py sync    # 全量对齐+新实体分类
#
# 消费方（统一 import 本模块，不各写名单）：
#   theme_wave_build/build_causal_state_v2.py（v1 不动=已训模型红线）
#   Lushan/app/theme_pool/data.py::display_pools
#   kpl_entities.build()（每日链钩子：新实体自动分类/进复核队列）
#   龙头榜/探针类分析脚本
import json
import os
import re
import sys
import time

import pandas as pd

if __package__ in (None, ''):
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
        os.path.dirname(os.path.abspath(__file__))))))
from AshareData.paths import BUILT_DATA_DIR  # noqa: E402

MISC = f'{BUILT_DATA_DIR}/misc'
LIST_PATH = f'{MISC}/nontheme_list.json'           # 实时名单 eid -> 记录
LOG_PATH = f'{MISC}/nontheme_filter_log.jsonl'     # 追加式审计：分类/改名/剔除决策
ENTITIES = f'{MISC}/kpl_theme_entities.parquet'

INCLUDE_EVENT_THEMES = True   # True=保留 C 资本运作类（并购重组等事件题材）；False=一并剔除
SUSPECT_ROWS = 5000           # 结构哨兵：未分类但成员行超此数 → 高优先待复核（ST板块 22930 行画像）

# 显式名单（2026-12-10 人工审定）：eid -> (桶, 名称, 理由)
SEED = {
    # A 状态/风格类
    33: ('A状态风格', 'ST板块', '按上市状态聚合，非题材'),
    204: ('A状态风格', 'ST摘帽', '状态切换，非题材'),
    36: ('A状态风格', '摘帽', '状态切换，非题材'),
    18: ('A状态风格', '次新股', '按上市时间聚合，非题材'),
    5: ('A状态风格', '新股与次新股', '按上市时间聚合，非题材'),
    318: ('A状态风格', '次新股(注册制次新股)', '按上市时间聚合，非题材'),
    24: ('A状态风格', '开板次新', '按上市时间聚合，非题材'),
    31: ('A状态风格', '超跌', '价格状态标签，非题材'),
    316: ('A状态风格', '低价股', '价格状态标签，非题材'),
    212: ('A状态风格', '低价', '价格状态标签，非题材'),
    518: ('A状态风格', '破净股概念', '估值状态标签，非题材'),
    # B 财报/送转类
    17: ('B财报送转', '业绩增长', '财报口径，非题材'),
    444: ('B财报送转', '一季报增长', '财报口径，非题材'),
    427: ('B财报送转', '中报增长', '财报口径，非题材'),
    386: ('B财报送转', '三季报增长', '财报口径，非题材'),
    400: ('B财报送转', '年报增长', '财报口径，非题材'),
    254: ('B财报送转', '年报预增', '财报口径，非题材'),
    1: ('B财报送转', '高送转', '送转事件，非题材'),
    92: ('B财报送转', '送转预期', '送转事件，非题材'),
    35: ('B财报送转', '送转填权', '送转事件，非题材'),
    # C 资本运作事件类（默认保留，INCLUDE_EVENT_THEMES 控制）
    90: ('C资本运作', '并购重组', '资本运作事件，实务当题材用（待用户拍板）'),
    99: ('C资本运作', '股权转让', '资本运作事件，实务当题材用（待用户拍板）'),
    460: ('C资本运作', '实控人变更', '资本运作事件，实务当题材用（待用户拍板）'),
    148: ('C资本运作', '股份回购', '资本运作事件（待用户拍板）'),
    333: ('C资本运作', '举牌', '资本运作事件（待用户拍板）'),
    225: ('C资本运作', '分拆上市预期', '资本运作事件（待用户拍板）'),
    516: ('C资本运作', '中电科重组', '特定集团重组事件（待用户拍板）'),
    525: ('C资本运作', '首发经济', '政策题材边界（倾向保留）'),
}
FILTER_BUCKETS = ('A状态风格', 'B财报送转')      # 默认剔除桶
EVENT_BUCKETS = ('C资本运作', 'C规则')          # 随 INCLUDE_EVENT_THEMES 开关

# 命名规律（覆盖未来变体）：命中即自动归桶
RULES_AB = re.compile(
    r'ST|摘帽|次新|新股|超跌|低价|破净|业绩|预增|预亏|预盈|扭亏|增长|送转|高送转|'
    r'退市|除权|填权|季报|年报|中报|半年报')
RULES_C = re.compile(r'并购|重组|股权转让|实控人|举牌|回购|减持|增发|定增|借壳|分拆|上市')


def _now() -> str:
    return time.strftime('%Y-%m-%dT%H:%M:%S')


def _log(rec: dict) -> None:
    with open(LOG_PATH, 'a', encoding='utf-8') as fh:
        fh.write(json.dumps(rec, ensure_ascii=False) + '\n')


def load() -> dict:
    """实时名单（seed 为底、json 增量覆盖）-> {int(eid): rec}。"""
    out = {e: {'bucket': b, 'name': n, 'reason': r, 'kind': 'seed',
               'hit': '', 'ts': '2026-12-10'}
           for e, (b, n, r) in SEED.items()}
    if os.path.exists(LIST_PATH):
        for e, rec in json.load(open(LIST_PATH, encoding='utf-8')).items():
            out[int(e)] = rec
    return out


def _save(lst: dict) -> None:
    tmp = f'{LIST_PATH}.tmp{os.getpid()}'
    json.dump({str(e): r for e, r in sorted(lst.items())}, open(tmp, 'w', encoding='utf-8'),
              ensure_ascii=False, indent=1)
    os.replace(tmp, LIST_PATH)


def classify(name: str):
    """命名正则分类 -> (桶, 命中词)；未命中 -> (None, None) 进待复核。"""
    m = RULES_AB.search(name)
    if m:
        return 'A/B规则', m.group(0)
    m = RULES_C.search(name)
    if m:
        return 'C规则', m.group(0)
    return None, None


def _active_buckets() -> tuple:
    return FILTER_BUCKETS + (() if INCLUDE_EVENT_THEMES else EVENT_BUCKETS)


def filtered_ids() -> set:
    """消费方接口：当前应剔除的实体 id 集合。"""
    ab = _active_buckets()
    return {e for e, r in load().items() if r['bucket'] in ab}


def sync(entities=None) -> dict:
    """调度：实体表全量对齐 → 新实体分类（正则自动/未命中待复核）→ 改名重审 → 落盘记日志。"""
    if entities is None:
        entities = pd.read_parquet(ENTITIES)
    lst = load()
    stat = {'seed': 0, 'auto': 0, 'pending': 0, 'rename': 0}
    for r in entities.itertuples():
        eid, name = int(r.entity_id), str(r.name_cur)
        if eid in lst:
            if lst[eid]['name'] != name:            # 改名 → 重审并记日志
                bucket, hit = classify(name)
                if bucket is None and eid in SEED:  # seed 改名后仍按 seed 桶
                    bucket = SEED[eid][0]
                lst[eid].update(name=name, bucket=bucket or lst[eid]['bucket'],
                                hit=hit or '', ts=_now())
                _log({'ts': _now(), 'action': 'rename', 'eid': eid, 'name': name,
                      'bucket': lst[eid]['bucket'], 'hit': hit or ''})
                stat['rename'] += 1
            stat[lst[eid]['kind'] if lst[eid]['kind'] in stat else 'pending'] += 1
            continue
        bucket, hit = classify(name)
        if bucket is not None:
            rec = {'bucket': bucket, 'name': name, 'reason': f'正则自动({hit})',
                   'kind': 'auto', 'hit': hit, 'ts': _now()}
            stat['auto'] += 1
        else:
            note = '待复核'
            if getattr(r, 'n_rows', 0) >= SUSPECT_ROWS:
                note = f'待复核·结构哨兵(n_rows={int(r.n_rows)}≥{SUSPECT_ROWS})'
            rec = {'bucket': '待复核', 'name': name, 'reason': note,
                   'kind': 'pending', 'hit': '', 'ts': _now()}
            stat['pending'] += 1
        lst[eid] = rec
        _log({'ts': rec['ts'], 'action': 'classify', 'eid': eid, 'name': name,
              'bucket': rec['bucket'], 'hit': rec['hit'], 'reason': rec['reason']})
    _save(lst)
    print(f"[nontheme] 名单 {len(lst)} 条（本次 seed {stat['seed']} 自动 {stat['auto']} "
          f"待复核 {stat['pending']} 改名 {stat['rename']}）| 剔除实体 {len(filtered_ids())} 个")
    return stat


def query(pat: str = '') -> None:
    """一键查询：剔了谁 / 何时 / 命中什么 / 当前状态。pat 匹配 名称/eid/桶/命中词。"""
    lst = load()
    ab = _active_buckets()
    pat = str(pat).lower()
    rows = []
    for e, r in sorted(lst.items(), key=lambda kv: (kv[1]['bucket'], kv[0])):
        status = '剔除' if r['bucket'] in ab else ('待复核' if r['bucket'] == '待复核' else '保留')
        blob = f"{e} {r['name']} {r['bucket']} {r.get('hit','')} {r['reason']}".lower()
        if not pat:                      # 默认只看已分类（剔除/保留）；查队列用 query 待复核
            if r['kind'] == 'pending':
                continue
        elif pat not in blob:
            continue
        rows.append((e, r['name'], r['bucket'], r['kind'], r.get('hit', '') or '-',
                     r['ts'], status, r['reason']))
    print(f"{'eid':>5}  {'名称':<16} {'桶':<8} {'来源':<8} {'命中':<6} {'分类时间':<20} {'状态':<4} 备注")
    for row in rows:
        print(f"{row[0]:>5}  {row[1]:<16} {row[2]:<8} {row[3]:<8} {row[4]:<6} {row[5]:<20} {row[6]:<4} {row[7]}")
    n_ex = sum(1 for r in rows if r[6] == '剔除')
    n_pend = sum(1 for r in lst.values() if r['kind'] == 'pending')
    print(f'--- 共 {len(rows)} 条（剔除 {n_ex} / 保留 {sum(1 for r in rows if r[6]=="保留")} '
          f'/ 待复核 {sum(1 for r in rows if r[6]=="待复核")}）| 待复核队列 {n_pend} 条'
          f'（query 待复核 查看）| 审计日志 {LOG_PATH}')


if __name__ == '__main__':
    cmd = sys.argv[1] if len(sys.argv) > 1 else 'query'
    if cmd == 'sync':
        sync()
    else:
        query(sys.argv[2] if len(sys.argv) > 2 else '')
