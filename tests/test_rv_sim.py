"""Модульні тести (верифікація алгоритмів). Запуск: python -m pytest -q"""
import math

import numpy as np
import pytest

from rv_sim import distributions as d
from rv_sim.base_generator import LehmerGenerator
from rv_sim.models import build_models
from rv_sim.stats_tests import chi2_continuous, kolmogorov


class FixedU:
    """Фіктивний БГВЧ, що повертає наперед задані значення u (для ручної перевірки формул)."""

    def __init__(self, values):
        self.v = np.asarray(values, float)
        self.pos = 0

    def random(self, n):
        r = self.v[self.pos:self.pos + n]
        self.pos += n
        return r


def test_park_miller_reference_value():
    g = LehmerGenerator(1, "park_miller")
    for _ in range(10000):
        z = g.next_int()
    assert z == 1043618065  # контрольне значення з роботи Park & Miller (1988)


def test_block_generation_equals_recurrence():
    a = LehmerGenerator(42).random(10000)
    g = LehmerGenerator(42)
    b = np.array([g.random_scalar() for _ in range(10000)])
    assert np.array_equal(a, b)


def test_randu_planes():
    u = LehmerGenerator(1, "randu").random(3000)
    w = 9 * u[:-2] - 6 * u[1:-1] + u[2:]
    assert np.max(np.abs(w - np.round(w))) < 1e-9


def test_inverse_formulas_by_hand():
    assert d.uniform(FixedU([0.25]), 1, 2, 8)[0] == pytest.approx(3.5)
    assert d.exponential(FixedU([0.5]), 1, 0.5)[0] == pytest.approx(2 * math.log(2))
    assert d.weibull(FixedU([math.exp(-1)]), 1, 2, 3)[0] == pytest.approx(3.0)
    # трикутний: u = F(c) = (c-a)/(b-a) -> x = c
    assert d.triangular(FixedU([1 / 3 - 1e-12]), 1, 1, 3, 7)[0] == pytest.approx(3.0, abs=1e-5)


def test_box_muller_by_hand():
    z = d.normal_box_muller(FixedU([math.exp(-0.5), 0.0]), 2)
    assert z[0] == pytest.approx(1.0)
    assert z[1] == pytest.approx(0.0, abs=1e-12)


def test_clt_by_hand():
    z = d.normal_clt(FixedU([0.5] * 12), 1)
    assert z[0] == pytest.approx(0.0)
    z = d.normal_clt(FixedU([1.0] * 12), 1)
    assert z[0] == pytest.approx(6.0)  # межа діапазону ЦГТ-методу


def test_discrete_table_by_hand():
    vals, pr = [1, 2, 3, 4, 5], [0.1, 0.25, 0.35, 0.2, 0.1]
    x = d.discrete_table(FixedU([0.05, 0.1, 0.34, 0.36, 0.69, 0.71, 0.95]), 7, vals, pr)
    assert list(x) == [1, 2, 2, 3, 3, 4, 5]


def test_poisson_product_by_hand():
    # e^{-3} ≈ 0.0498: 0.5*0.5*0.5*0.5*0.5 = 0.031 < 0.0498 після 5-го множника -> X = 4
    x = d.poisson_product(FixedU([0.5] * 5), 1, 3.0)
    assert x[0] == 4


@pytest.mark.parametrize("key", list(build_models().keys()))
def test_moments_match_theory(key):
    m = build_models()[key]
    x = m.sampler(LehmerGenerator(2024), 200000)
    se = math.sqrt(m.var / x.size)
    assert abs(x.mean() - m.mean) < 5 * se
    assert abs(x.var() - m.var) / m.var < 0.03


@pytest.mark.parametrize("key", [k for k, m in build_models().items() if m.kind == "cont"])
def test_goodness_of_fit(key):
    m = build_models()[key]
    x = m.sampler(LehmerGenerator(99), 20000)
    assert kolmogorov(x, m.cdf).p_value > 0.001
    assert chi2_continuous(x, m.cdf).p_value > 0.001
