"""
Базові генератори псевдовипадкових чисел (БГВЧ), рівномірно розподілених на (0, 1).

Реалізовано мультиплікативний конгруентний генератор Лемера
    z[i+1] = a * z[i]  (mod m),   u[i] = z[i] / m.

Підтримуються два набори параметрів:
  * "park_miller"  – «мінімальний стандарт» Парка–Міллера: a = 16807, m = 2^31 - 1;
  * "randu"        – історичний генератор RANDU (IBM, 1960-ті): a = 65539, m = 2^31
                      (відомий своєю незадовільною якістю; використовується у
                      факторному експерименті як «поганий» рівень фактора).

Для швидкодії послідовність генерується блоками з використанням
«стрибка вперед»: z[i+k] = (a^k mod m) * z[i] mod m. Результат точно
збігається з поелементним обчисленням рекурентного співвідношення.
"""
from __future__ import annotations

import numpy as np

GENERATORS = {
    "park_miller": {"a": 16807, "m": 2**31 - 1},
    "randu": {"a": 65539, "m": 2**31},
}

_BLOCK = 4096


class LehmerGenerator:
    """Мультиплікативний конгруентний генератор Лемера."""

    def __init__(self, seed: int = 12345, kind: str = "park_miller"):
        if kind not in GENERATORS:
            raise ValueError(f"Невідомий тип генератора: {kind}")
        p = GENERATORS[kind]
        self.kind = kind
        self.a = p["a"]
        self.m = p["m"]
        seed = int(seed) % self.m
        if seed == 0:
            seed = 1
        if kind == "randu" and seed % 2 == 0:  # RANDU потребує непарного зерна
            seed += 1
        self.state = seed
        # степені a^1 ... a^B (mod m) для блочного стрибка вперед
        pows = np.empty(_BLOCK, dtype=np.int64)
        x = 1
        for k in range(_BLOCK):
            x = (x * self.a) % self.m
            pows[k] = x
        self._pows = pows

    # ------------------------------------------------------------------
    def next_int(self) -> int:
        """Один крок рекурентного співвідношення (еталонна реалізація)."""
        self.state = (self.a * self.state) % self.m
        return self.state

    def random_scalar(self) -> float:
        return self.next_int() / self.m

    def random(self, n: int) -> np.ndarray:
        """Масив з n чисел, рівномірно розподілених на (0, 1)."""
        n = int(n)
        out = np.empty(n, dtype=np.int64)
        pos = 0
        z = self.state
        while pos < n:
            b = min(_BLOCK, n - pos)
            blk = (self._pows[:b] * z) % self.m  # добуток < 2^62, переповнення немає
            out[pos:pos + b] = blk
            z = int(blk[-1])
            pos += b
        self.state = z
        return out.astype(np.float64) / self.m

    def period_estimate(self, limit: int = 10**7) -> int | None:
        """Пошук періоду послідовності (для малих m) шляхом прямого перебору."""
        z0 = self.state
        z = z0
        for i in range(1, limit + 1):
            z = (self.a * z) % self.m
            if z == z0:
                return i
        return None
