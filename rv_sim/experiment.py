"""
Планування та обробка факторних експериментів з моделлю.

1) Повний факторний експеримент (ПФЕ) типу 2^3 з m паралельними дослідами.
   Відгук: y = λ = sqrt(N)·D_N — статистика Колмогорова для згенерованої
   вибірки нормальної ВВ N(10; 2). При «ідеальному» генераторі розподіл λ не
   залежить від N (M[λ] ≈ 0,87), тому будь-який значущий вплив факторів
   свідчить про систематичне відхилення закону розподілу.

   Фактори (кодовані рівні −1 / +1):
     X1 – обсяг вибірки N:              1 000 / 20 000;
     X2 – метод генерування:           ЦГТ-12 / Бокса–Мюллера;
     X3 – базовий генератор (БГВЧ):     RANDU / Парка–Міллера.

   Обробка: перевірка однорідності дисперсій (критерій Кохрена),
   розрахунок коефіцієнтів регресії, перевірка значущості (критерій
   Стьюдента), перевірка адекватності (критерій Фішера).

2) Однофакторний дисперсійний аналіз (ANOVA): вплив методу генерування
   нормальної ВВ (Бокса–Мюллера / полярний / ЦГТ-12) на λ при N = 50 000.
"""
from __future__ import annotations

import itertools
import math
from dataclasses import dataclass

import numpy as np
from scipy import stats

from . import distributions as d
from .base_generator import LehmerGenerator
from .stats_tests import kolmogorov

MU, SIGMA = 10.0, 2.0
NORM_CDF = stats.norm(MU, SIGMA).cdf

LEVELS = {
    "X1": {-1: 1000, +1: 20000},
    "X2": {-1: "clt", +1: "box_muller"},
    "X3": {-1: "randu", +1: "park_miller"},
}
METHODS = {"clt": d.normal_clt, "box_muller": d.normal_box_muller, "polar": d.normal_polar}


def make_seed(*key) -> int:
    """Незалежні зерна для паралельних дослідів (через SeedSequence, щоб уникнути
    кореляції початкових відрізків послідовностей Лемера при близьких зернах)."""
    return int(np.random.SeedSequence(list(key)).generate_state(1)[0] % (2**31 - 2)) + 1


def one_run(n, method, base, seed) -> float:
    g = LehmerGenerator(seed, base)
    x = METHODS[method](g, n, MU, SIGMA)
    return kolmogorov(x, NORM_CDF).lam


@dataclass
class FFEResult:
    plan: np.ndarray          # N x 3 (кодовані)
    names: list               # імена стовпців регресії
    Xfull: np.ndarray         # N x 8
    Y: np.ndarray             # N x m
    ymean: np.ndarray
    s2: np.ndarray
    G: float
    G_crit: float
    b: np.ndarray
    s_b: float
    t: np.ndarray
    t_crit: float
    significant: np.ndarray
    y_hat: np.ndarray
    s2_ad: float
    F: float
    F_crit: float
    df_ad: int
    m: int


def cochran_crit(alpha, N, m):
    f1, f2 = m - 1, N
    Fq = stats.f.ppf(1 - alpha / f2, f1, (f2 - 1) * f1)
    return Fq / (Fq + f2 - 1)


def full_factorial(m=10, alpha=0.05, seed0=20261207) -> FFEResult:
    plan = np.array(list(itertools.product([-1, 1], repeat=3)))[:, ::-1]  # X1 змінюється найчастіше
    Nrows = plan.shape[0]
    Y = np.empty((Nrows, m))
    for i, (x1, x2, x3) in enumerate(plan):
        for j in range(m):
            seed = make_seed(seed0, i, j)
            Y[i, j] = one_run(LEVELS["X1"][x1], LEVELS["X2"][x2], LEVELS["X3"][x3], seed)
    ymean = Y.mean(axis=1)
    s2 = Y.var(axis=1, ddof=1)
    G = s2.max() / s2.sum()
    G_crit = cochran_crit(alpha, Nrows, m)

    x1, x2, x3 = plan.T
    names = ["b0", "b1", "b2", "b3", "b12", "b13", "b23", "b123"]
    X = np.column_stack([np.ones(Nrows), x1, x2, x3, x1 * x2, x1 * x3, x2 * x3, x1 * x2 * x3])
    b = X.T @ ymean / Nrows
    s2_repr = s2.mean()                       # дисперсія відтворюваності
    s_b = math.sqrt(s2_repr / (Nrows * m))
    t = np.abs(b) / s_b
    df_e = Nrows * (m - 1)
    t_crit = stats.t.ppf(1 - alpha / 2, df_e)
    sig = t > t_crit
    sig[0] = True
    y_hat = X[:, sig] @ b[sig]
    d_cnt = int(sig.sum())
    df_ad = Nrows - d_cnt
    if df_ad > 0:
        s2_ad = m / df_ad * ((y_hat - ymean) ** 2).sum()
        F = s2_ad / s2_repr
        F_crit = stats.f.ppf(1 - alpha, df_ad, df_e)
    else:
        s2_ad, F, F_crit = float("nan"), float("nan"), float("nan")
    return FFEResult(plan, names, X, Y, ymean, s2, G, G_crit, b, s_b, t, t_crit, sig,
                     y_hat, s2_ad, F, F_crit, df_ad, m)


@dataclass
class AnovaResult:
    groups: dict
    means: dict
    SS_between: float
    SS_within: float
    df_b: int
    df_w: int
    F: float
    F_crit: float
    p: float


def anova_methods(n=50000, reps=15, alpha=0.05, seed0=777) -> AnovaResult:
    groups = {}
    for k, meth in enumerate(["box_muller", "polar", "clt"]):
        groups[meth] = np.array([one_run(n, meth, "park_miller", make_seed(seed0, k, j))
                                 for j in range(reps)])
    allv = np.concatenate(list(groups.values()))
    gm = allv.mean()
    SSb = sum(len(v) * (v.mean() - gm) ** 2 for v in groups.values())
    SSw = sum(((v - v.mean()) ** 2).sum() for v in groups.values())
    df_b = len(groups) - 1
    df_w = allv.size - len(groups)
    F = (SSb / df_b) / (SSw / df_w)
    return AnovaResult(groups, {k: v.mean() for k, v in groups.items()}, SSb, SSw, df_b, df_w, F,
                       stats.f.ppf(1 - alpha, df_b, df_w), stats.f.sf(F, df_b, df_w))
