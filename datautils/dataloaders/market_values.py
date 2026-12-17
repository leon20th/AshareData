"""Normalization shared by market readers."""
import html
import math
import re


def stock_code(value):
    match = re.search(r"(?<!\d)\d{6}(?!\d)", str(value))
    if not match:
        raise ValueError(f"无效股票代码：{value}")
    return match.group()


def finite(value):
    try:
        number = float(value)
        return number if math.isfinite(number) else None
    except (TypeError, ValueError):
        return None


def clean_text(value, limit=2000):
    return " ".join(html.unescape(re.sub(r"<[^>]+>", "", str(value or ""))).split())[:limit]


def date_text(value):
    raw = str(value or "").replace("-", "")[:8]
    if len(raw) == 8 and raw.isdigit():
        return f"{raw[:4]}-{raw[4:6]}-{raw[6:]}"
    return ""
