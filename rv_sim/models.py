"""
Реєстр досліджуваних законів розподілу: метод генерування + теоретичні
характеристики (функція розподілу / ряд розподілу, M[X], D[X]).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
from scipy import stats

from . import distributions as d


@dataclass
class RVModel:
    key: str
    title: str
    method: str
    params: str
    kind: str                       # "cont" | "disc"
    sampler: Callable               # (gen, n) -> ndarray
    mean: float
    var: float
    cdf: Callable | None = None     # для неперервних
    pdf: Callable | None = None
    support: tuple | None = None    # для дискретних: (values, probs)
    extra: dict = field(default_factory=dict)


def _disc_support(dist, kmin, kmax):
    vals = np.arange(kmin, kmax + 1)
    pr = dist.pmf(vals)
    pr[-1] = 1 - pr[:-1].sum()  # «хвіст»
    return vals, pr


TABLE_VALUES = [1, 2, 3, 4, 5]
TABLE_PROBS = [0.10, 0.25, 0.35, 0.20, 0.10]


def build_models() -> dict[str, RVModel]:
    M = {}

    def add(m: RVModel):
        M[m.key] = m

    U = stats.uniform(loc=2, scale=6)
    add(RVModel("uniform", "Рівномірний R(2; 8)", "Обернена функція", "a = 2, b = 8", "cont",
                lambda g, n: d.uniform(g, n, 2, 8), U.mean(), U.var(), U.cdf, U.pdf))

    E = stats.expon(scale=1 / 0.5)
    add(RVModel("exponential", "Експоненціальний", "Обернена функція", "λ = 0,5", "cont",
                lambda g, n: d.exponential(g, n, 0.5), E.mean(), E.var(), E.cdf, E.pdf))

    W = stats.weibull_min(c=2.0, scale=3.0)
    add(RVModel("weibull", "Вейбулла", "Обернена функція", "k = 2, λ = 3", "cont",
                lambda g, n: d.weibull(g, n, 2.0, 3.0), W.mean(), W.var(), W.cdf, W.pdf))

    T = stats.triang(c=(3 - 1) / (7 - 1), loc=1, scale=6)
    add(RVModel("triangular", "Трикутний", "Обернена функція", "a = 1, c = 3, b = 7", "cont",
                lambda g, n: d.triangular(g, n, 1, 3, 7), T.mean(), T.var(), T.cdf, T.pdf))

    N = stats.norm(loc=10, scale=2)
    add(RVModel("normal_bm", "Нормальний N(10; 2)", "Бокса–Мюллера", "μ = 10, σ = 2", "cont",
                lambda g, n: d.normal_box_muller(g, n, 10, 2), N.mean(), N.var(), N.cdf, N.pdf))
    add(RVModel("normal_polar", "Нормальний N(10; 2)", "Полярний (Марсальї)", "μ = 10, σ = 2", "cont",
                lambda g, n: d.normal_polar(g, n, 10, 2), N.mean(), N.var(), N.cdf, N.pdf))
    add(RVModel("normal_clt", "Нормальний N(10; 2)", "ЦГТ (12 доданків)", "μ = 10, σ = 2", "cont",
                lambda g, n: d.normal_clt(g, n, 10, 2), N.mean(), N.var(), N.cdf, N.pdf))

    Er = stats.gamma(a=3, scale=1 / 2.0)
    add(RVModel("erlang", "Ерланга 3-го порядку", "Сума експоненціальних", "k = 3, λ = 2", "cont",
                lambda g, n: d.erlang(g, n, 3, 2.0), Er.mean(), Er.var(), Er.cdf, Er.pdf))

    add(RVModel("rejection", "Параболічний (Єпанечникова)", "Неймана (відбору)",
                "f(x) = 0,75(1 − x²), |x| ≤ 1", "cont",
                lambda g, n: d.rejection(g, n, d.epanechnikov_pdf, -1, 1, 0.75),
                0.0, 0.2, d.epanechnikov_cdf, d.epanechnikov_pdf, extra={"accept": 1 / 1.5}))

    vals = np.array(TABLE_VALUES)
    pr = np.array(TABLE_PROBS)
    mt = float((vals * pr).sum())
    add(RVModel("table", "Дискретний (заданий рядом)", "Табличний", "x = 1…5; p = 0,10; 0,25; 0,35; 0,20; 0,10", "disc",
                lambda g, n: d.discrete_table(g, n, vals, pr), mt, float((vals ** 2 * pr).sum() - mt ** 2),
                support=(vals, pr)))

    P = stats.poisson(3.0)
    add(RVModel("poisson", "Пуассона", "Метод добутків", "λ = 3", "disc",
                lambda g, n: d.poisson_product(g, n, 3.0), 3.0, 3.0, support=_disc_support(P, 0, 11)))

    B = stats.binom(10, 0.3)
    add(RVModel("binomial", "Біноміальний", "Випробування Бернуллі", "n = 10, p = 0,3", "disc",
                lambda g, n: d.binomial_bernoulli(g, n, 10, 0.3), B.mean(), B.var(),
                support=_disc_support(B, 0, 10)))

    G = stats.geom(0.25)
    add(RVModel("geometric", "Геометричний", "Обернена функція", "p = 0,25", "disc",
                lambda g, n: d.geometric(g, n, 0.25), G.mean(), G.var(), support=_disc_support(G, 1, 20)))
    return M
