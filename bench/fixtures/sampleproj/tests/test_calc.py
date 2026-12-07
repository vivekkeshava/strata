import pytest
from calc import line_total, apply_discount, round_money, tax, invoice_total


@pytest.mark.parametrize("q,p,exp", [(i, 2.5, i * 2.5) for i in range(12)])
def test_line_total(q, p, exp):
    assert line_total(q, p) == exp


@pytest.mark.parametrize("pct", [0, 10, 25, 50, 75, 100])
def test_apply_discount(pct):
    assert apply_discount(200, pct) == 200 * (1 - pct / 100)


def test_discount_rejects_negative():
    with pytest.raises(ValueError):
        apply_discount(10, -5)


@pytest.mark.parametrize("x,exp", [(1.234, 1.23), (9.999, 10.0), (0.5, 0.5), (3.14159, 3.14)])
def test_round_money_basic(x, exp):
    assert round_money(x) == exp


def test_round_money_half_up():
    assert round_money(2.675) == 2.68


@pytest.mark.parametrize("region", ["CA", "NY", "TX", "WA"])
def test_tax_known_regions(region):
    assert tax(100, region) > 0


def test_tax_unknown_region_is_zero():
    assert tax(100, "OR") == 0


def test_invoice_total():
    assert invoice_total([(2, 10.0), (1, 5.5)], "NY", 10) == 23.92
