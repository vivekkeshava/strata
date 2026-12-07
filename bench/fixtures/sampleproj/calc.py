"""Tiny invoicing helpers used as a benchmark fixture."""
from decimal import Decimal, ROUND_HALF_UP


def line_total(qty, unit_price):
    return qty * unit_price


def apply_discount(amount, pct):
    if pct < 0 or pct > 100:
        raise ValueError("pct out of range")
    return amount * (1 - pct / 100)


def round_money(x):
    return round(x, 2)          # bug: banker's rounding on floats


def tax(amount, region):
    rates = {"CA": 0.0725, "NY": 0.04, "TX": 0.0625, "WA": 0.065}
    return amount * rates[region]   # bug: KeyError for unknown regions


def invoice_total(lines, region, discount_pct=0):
    sub = sum(line_total(q, p) for q, p in lines)
    sub = apply_discount(sub, discount_pct)
    return round_money(sub + tax(sub, region))
