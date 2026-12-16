"""Collect diverse public excerpts, with a chronological holdout and template dedup."""

import gzip
import json
import random
import re
import sqlite3
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2] / "dataset"
OUT = ROOT / "built_data/event_text"
PATTERNS = [
    "立案|制裁|起诉|处罚|诉讼|仲裁|留置|调查|刑事|问询|违法|禁令|监管函",
    "破产|违约|退市|冻结|逾期|风险警示|停产|事故|减值|债务|安全隐患",
    "不涉及|未收到|否认|澄清|传闻|网传|不属实|解除|撤销|终止|并未|不存在",
    "下滑|预亏|转亏|亏损|同比下降|业绩下修|同比减少",
    "预增|净利润|盈利|扭亏|营收|业绩|毛利率",
    "中标|签订|量产|订单|合同|投产|获批|获准|突破|合作",
    "增持|减持|质押|回购|解禁|减资|分红|收购|重组|控制权",
    "政策|补贴|国务院|工信部|价格|涨价|关税|降息|需求",
]
RULES = list(map(re.compile, PATTERNS))
CATEGORIES = [
    "法律监管",
    "经营危机",
    "澄清解除",
    "业绩恶化",
    "业绩改善",
    "业务进展",
    "资本运作",
    "行业政策",
    "一般",
]


def bucket(text):
    return next((i for i, r in enumerate(RULES) if r.search(text)), 8)


def main():
    if (OUT / "samples.jsonl").exists():
        raise SystemExit("Preserving frozen samples used by the label ledger")
    rng = random.Random(217)
    bank = defaultdict(list)
    seen = set()

    def add(day, src, text):
        text = " ".join(text.split())[:220]
        template = re.sub(r"\d+|\W", "", text)[:65]
        if len(template) < 12 or template in seen:
            return
        seen.add(template)
        split = "test" if day[:4] >= "2025" else "train"
        group = bank[split, src, bucket(text)]
        group.append(dict(day=day, src=src, text=text, split=split))

    for src in ("cls", "em724"):
        for path in sorted((ROOT / "scrap_data" / ("news_" + src)).glob("20*.json")):
            for row in json.loads(path.read_bytes()):
                if rng.random() > 0.16:
                    continue
                body = row.get("content") or row.get("summary") or row.get("title") or ""
                add(path.stem, src, body)
    db = sqlite3.connect(
        f"file:{ROOT}/scrap_data/sina_ann/history_20200101/ann.sqlite?mode=ro", uri=True
    )
    for day, title, body in db.execute(
        "select day,title,body from docs join base using(id) where error=''"
    ):
        text = gzip.decompress(body).decode()
        text = re.sub("本公司.{0,100}?重大遗漏[。.]?", "", text[:800])
        add(day, "ann", title + " " + text[:180])
    sample = []
    for (split, src, label), rows in sorted(bank.items()):
        rng.shuffle(rows)
        n = (320 if split == "train" else 60) if src != "ann" else (140 if split == "train" else 35)
        sample.extend(rows[:n])
    rng.shuffle(sample)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "samples.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in sample))
    print(len(sample), len(seen))


if __name__ == "__main__":
    main()
