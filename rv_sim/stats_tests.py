"""
Статистична обробка вибірок і перевірка гіпотез про закон розподілу:
  * точкові оцінки (середнє, дисперсія, асиметрія, ексцес);
  * критерій згоди χ² Пірсона (неперервні та дискретні ВВ);
  * критерій Колмогорова (неперервні ВВ).
Статистики критеріїв обчислюються власним кодом, з бібліотеки SciPy
беруться лише квантилі розподілів χ² та Колмогорова.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy import stats


@dataclass
class Moments:
    n: int
    mean: float
    var: float
    skew: float
    kurt: float  # ексцес


def moments(x: np.ndarray) -> Moments:
    x = np.asarray(x, dtype=float)
    n = x.size
    m = x.mean()
    d = x - m
    s2 = (d ** 2).sum() / (n - 1)
    m2 = (d ** 2).mean()
    m3 = (d ** 3).mean()
    m4 = (d ** 4).mean()
    return Moments(n, m, s2, m3 / m2 ** 1.5, m4 / m2 ** 2 - 3.0)


@dataclass
class ChiResult:
    chi2: float
    df: int
    crit: float
    p_value: float
    accepted: bool
    edges: np.ndarray
    observed: np.ndarray
    expected: np.ndarray


def _merge_small(obs, exp, edges=None, min_exp=5.0):
    """Об'єднання сусідніх інтервалів з очікуваною частотою < min_exp."""
    obs, exp = list(obs), list(exp)
    edges = list(edges) if edges is not None else None
    i = 0
    while i < len(exp):
        if exp[i] < min_exp and len(exp) > 1:
            j = i + 1 if i + 1 < len(exp) else i - 1
            lo, hi = min(i, j), max(i, j)
            exp[lo] += exp[hi]
            obs[lo] += obs[hi]
            del exp[hi], obs[hi]
            if edges is not None:
                del edges[hi]
            i = max(0, lo - 1) if j < i else lo
        else:
            i += 1
    return np.array(obs, float), np.array(exp, float), (np.array(edges) if edges is not None else None)


def chi2_continuous(x, cdf, k=None, n_params=0, alpha=0.05) -> ChiResult:
    """Критерій χ² для неперервної ВВ на рівних інтервалах між min та max вибірки."""
    x = np.asarray(x, float)
    n = x.size
    if k is None:
        k = int(round(1 + 3.322 * math.log10(n)))  # формула Стерджеса
    edges = np.linspace(x.min(), x.max(), k + 1)
    obs, _ = np.histogram(x, bins=edges)
    # крайні інтервали розширюємо до нескінченності, щоб Σp = 1
    probs = np.diff(np.concatenate([[0.0], cdf(edges[1:-1]), [1.0]]))
    exp = n * probs
    obs, exp, edges2 = _merge_small(obs, exp, edges[:-1])
    edges = np.append(edges2, edges[-1])  # ліві межі об'єднаних інтервалів + права межа
    chi = float(((obs - exp) ** 2 / exp).sum())
    df = len(obs) - 1 - n_params
    crit = float(stats.chi2.ppf(1 - alpha, df))
    p = float(stats.chi2.sf(chi, df))
    return ChiResult(chi, df, crit, p, chi < crit, edges, obs, exp)


def chi2_discrete(x, values, probs, n_params=0, alpha=0.05) -> ChiResult:
    """Критерій χ² для дискретної ВВ (значення з малою ймовірністю об'єднуються)."""
    x = np.asarray(x)
    n = x.size
    values = np.asarray(values)
    probs = np.asarray(probs, float)
    obs = np.array([(x == v).sum() for v in values], float)
    # хвіст «≥ останнє значення» для нескінченних розподілів
    obs[-1] += (x > values[-1]).sum()
    exp = n * probs
    obs, exp, edges = _merge_small(obs, exp, values.astype(float))
    chi = float(((obs - exp) ** 2 / exp).sum())
    df = len(obs) - 1 - n_params
    crit = float(stats.chi2.ppf(1 - alpha, df))
    p = float(stats.chi2.sf(chi, df))
    return ChiResult(chi, df, crit, p, chi < crit, edges, obs, exp)


@dataclass
class KSResult:
    D: float
    lam: float        # λ = sqrt(n)·D
    crit_lam: float   # критичне значення λ_α
    p_value: float
    accepted: bool


def kolmogorov(x, cdf, alpha=0.05) -> KSResult:
    """Критерій Колмогорова: D = sup |F_n(x) - F(x)|."""
    x = np.sort(np.asarray(x, float))
    n = x.size
    F = cdf(x)
    i = np.arange(1, n + 1)
    d_plus = np.max(i / n - F)
    d_minus = np.max(F - (i - 1) / n)
    D = float(max(d_plus, d_minus))
    lam = math.sqrt(n) * D
    crit = float(stats.kstwobign.ppf(1 - alpha))
    p = float(stats.kstwobign.sf(lam))
    return KSResult(D, lam, crit, p, lam < crit)
