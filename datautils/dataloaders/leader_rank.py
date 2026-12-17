"""vp15 有效股票的全市场具体名次；同分并列，缺失与不合格股票不排名。"""
import math
import pandas as pd


def market_ranks(frame):
    result = frame.copy()
    if 'code' in result:
        result['code'] = result['code'].map(lambda code: str(code).split('.')[-1].zfill(6))
    score = pd.to_numeric(result['vp15_score'], errors='coerce')
    valid = (pd.to_numeric(result['vp15_rank'], errors='coerce') > 0) & score.map(lambda v: math.isfinite(v))
    result['market_rank'] = score.where(valid).groupby(result['trade_date_idx']).rank(method='min', ascending=False)
    return result


def top_rank_mean(values, n=3):
    ranks = sorted(float(v) for v in values if v is not None and math.isfinite(float(v)) and float(v) >= 1)[:n]
    return sum(ranks) / len(ranks) if ranks else None
