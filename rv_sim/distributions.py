"""
Методи моделювання можливих значень випадкових величин (ВВ) із заданим
законом розподілу на основі базової послідовності u ~ R(0, 1).

Неперервні ВВ:
  * метод оберненої функції      – рівномірний, експоненціальний, Вейбулла,
                                    трикутний, Релея;
  * метод Бокса–Мюллера            – нормальний;
  * полярний метод Марсальї–Брея   – нормальний;
  * метод на основі ЦГТ (n = 12)   – нормальний (наближено);
  * метод суперпозиції (сума)      – Ерланга k-го порядку;
  * метод Неймана (відбору)        – довільна обмежена щільність на [a, b].

Дискретні ВВ:
  * табличний метод (обернена функція для дискретної ВВ) – довільний ряд розподілу;
  * метод добутків                 – Пуассона;
  * метод Бернуллі-випробувань     – біноміальний;
  * обернена функція               – геометричний.

Кожна функція повертає масив значень. Кількість використаних базових чисел
лічиться в атрибуті gen.used (для оцінки витратності методів).
"""
from __future__ import annotations

import math
from typing import Callable

import numpy as np

from .base_generator import LehmerGenerator


class CountingGenerator:
    """Обгортка над БГВЧ, що рахує кількість спожитих рівномірних чисел."""

    def __init__(self, base: LehmerGenerator):
        self.base = base
        self.used = 0

    def random(self, n: int) -> np.ndarray:
        self.used += int(n)
        return self.base.random(n)


# ======================================================================
# Неперервні розподіли — метод оберненої функції
# ======================================================================
def uniform(gen, n, a=0.0, b=1.0):
    """X = a + (b - a) u."""
    u = gen.random(n)
    return a + (b - a) * u


def exponential(gen, n, lam=1.0):
    """X = -ln(u) / λ  (використано, що 1-u та u однаково розподілені)."""
    u = gen.random(n)
    return -np.log(u) / lam


def weibull(gen, n, k=2.0, lam=1.0):
    """F(x) = 1 - exp(-(x/λ)^k)  ->  X = λ (-ln u)^(1/k)."""
    u = gen.random(n)
    return lam * (-np.log(u)) ** (1.0 / k)


def rayleigh(gen, n, sigma=1.0):
    """F(x) = 1 - exp(-x^2 / 2σ^2)  ->  X = σ sqrt(-2 ln u)."""
    u = gen.random(n)
    return sigma * np.sqrt(-2.0 * np.log(u))


def triangular(gen, n, a=0.0, c=0.5, b=1.0):
    """Трикутний розподіл (a – мінімум, c – мода, b – максимум)."""
    u = gen.random(n)
    fc = (c - a) / (b - a)
    left = a + np.sqrt(u * (b - a) * (c - a))
    right = b - np.sqrt((1.0 - u) * (b - a) * (b - c))
    return np.where(u < fc, left, right)


# ======================================================================
# Нормальний розподіл
# ======================================================================
def normal_box_muller(gen, n, mu=0.0, sigma=1.0):
    """Z1 = sqrt(-2 ln u1) cos(2π u2), Z2 = sqrt(-2 ln u1) sin(2π u2)."""
    m = (n + 1) // 2
    u1 = gen.random(m)
    u2 = gen.random(m)
    r = np.sqrt(-2.0 * np.log(u1))
    z = np.concatenate([r * np.cos(2 * np.pi * u2), r * np.sin(2 * np.pi * u2)])[:n]
    return mu + sigma * z


def normal_polar(gen, n, mu=0.0, sigma=1.0):
    """Полярний метод Марсальї–Брея (з відбором точок усередині кола)."""
    out = np.empty(0)
    while out.size < n:
        need = n - out.size
        m = int(need / 2 / (math.pi / 4)) + 16
        v1 = 2.0 * gen.random(m) - 1.0
        v2 = 2.0 * gen.random(m) - 1.0
        s = v1 * v1 + v2 * v2
        ok = (s > 0) & (s < 1)
        v1, v2, s = v1[ok], v2[ok], s[ok]
        f = np.sqrt(-2.0 * np.log(s) / s)
        out = np.concatenate([out, v1 * f, v2 * f])
    return mu + sigma * out[:n]


def normal_clt(gen, n, mu=0.0, sigma=1.0, k=12):
    """Наближений метод на основі ЦГТ: Z = (Σ u_i - k/2) / sqrt(k/12)."""
    u = gen.random(n * k).reshape(n, k)
    z = (u.sum(axis=1) - k / 2.0) / math.sqrt(k / 12.0)
    return mu + sigma * z


# ======================================================================
# Ерланга (сума k експоненціальних)
# ======================================================================
def erlang(gen, n, k=3, lam=1.0):
    """X = -(1/λ) ln(Π u_i), i = 1..k."""
    u = gen.random(n * k).reshape(n, k)
    return -np.log(np.prod(u, axis=1)) / lam


# ======================================================================
# Метод Неймана (відбору)
# ======================================================================
def rejection(gen, n, pdf: Callable[[np.ndarray], np.ndarray], a: float, b: float, fmax: float):
    """Відбір точок (x, y), x ~ R(a,b), y ~ R(0, fmax): приймаємо x, якщо y <= f(x)."""
    out = np.empty(0)
    eff = (1.0 / ((b - a) * fmax))  # теоретична ймовірність прийняття
    while out.size < n:
        m = int((n - out.size) / eff) + 16
        x = a + (b - a) * gen.random(m)
        y = fmax * gen.random(m)
        out = np.concatenate([out, x[y <= pdf(x)]])
    return out[:n]


def epanechnikov_pdf(x):
    """Тестова щільність для методу Неймана: f(x) = 3/4 (1 - x^2), x ∈ [-1, 1]."""
    return np.where(np.abs(x) <= 1, 0.75 * (1 - x * x), 0.0)


def epanechnikov_cdf(x):
    x = np.clip(x, -1, 1)
    return 0.5 + 0.75 * x - 0.25 * x ** 3


# ======================================================================
# Дискретні розподіли
# ======================================================================
def discrete_table(gen, n, values, probs):
    """Табличний метод: X = x_j, якщо F_{j-1} <= u < F_j."""
    values = np.asarray(values)
    cdf = np.cumsum(probs)
    cdf[-1] = 1.0
    u = gen.random(n)
    idx = np.searchsorted(cdf, u, side="right")
    return values[idx]


def poisson_product(gen, n, lam=3.0):
    """Метод добутків: X = min{k : Π_{i=1..k+1} u_i < e^{-λ}}."""
    lim = math.exp(-lam)
    res = np.zeros(n, dtype=np.int64)
    prod = np.ones(n)
    active = np.arange(n)
    while active.size:
        prod[active] *= gen.random(active.size)
        still = prod[active] >= lim
        res[active[still]] += 1
        active = active[still]
    return res


def binomial_bernoulli(gen, n, trials=10, p=0.3):
    """Сума trials випробувань Бернуллі."""
    u = gen.random(n * trials).reshape(n, trials)
    return (u < p).sum(axis=1)


def geometric(gen, n, p=0.25):
    """Кількість випробувань до першого успіху: X = ceil(ln u / ln(1-p)), X >= 1."""
    u = gen.random(n)
    return np.maximum(1, np.ceil(np.log(u) / math.log(1 - p))).astype(np.int64)
