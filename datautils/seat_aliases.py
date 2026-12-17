"""游资名录只表示席位关联，不能说明当日交易人。"""
import json
import re
import time
from collections import defaultdict

import requests

from AshareData.datautils.dataloaders.fundamentals import DATASET

CACHE = DATASET / "scrap_data" / "tushare_hm_list.json"


def seat_key(name):
    # 只消除营业部全称和简称的格式差异，不做地名或子串模糊匹配。
    return re.sub(r"股份有限公司|有限责任公司|有限公司|证券营业部$|营业部$|\s+", "", name)


def alias_index(items):
    index = defaultdict(list)
    for name, orgs in items:
        if not name or not orgs:
            continue
        if isinstance(orgs, str):
            try:
                orgs = json.loads(orgs)
            except ValueError:
                orgs = re.split("[、,，]", orgs)
        if isinstance(orgs, list):
            for org in orgs:
                if isinstance(org, str) and seat_key(org) and name not in index[seat_key(org)]:
                    index[seat_key(org)].append(name)
    return dict(index)


def seat_aliases(path=CACHE):
    try:
        return json.loads(path.read_text(encoding="utf8"))
    except (OSError, ValueError):
        return {}


def refresh(path=CACHE):
    cached = {}
    if path.is_file():
        try:
            cached = json.loads(path.read_text(encoding="utf8"))
            if time.time() - path.stat().st_mtime < 30 * 86400:
                return cached
        except (OSError, ValueError):
            pass
    from AshareData.datautils.market_fundamentals import _atomic, _token
    token = _token()
    if not token:
        return cached
    try:
        response = requests.post("https://api.tushare.pro", json={
            "api_name": "hm_list", "token": token, "params": {}, "fields": "name,orgs"
        }, timeout=5)
        response.raise_for_status()
        data = response.json().get("data")
        if data and data["fields"] == ["name", "orgs"]:
            index = alias_index(data["items"])
            if index:
                _atomic(path, index)
                return index
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return cached


if __name__ == "__main__":
    print("游资关联席位", len(refresh()))
