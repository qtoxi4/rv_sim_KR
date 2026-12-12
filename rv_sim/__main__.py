"""
Командний інтерфейс програми.

  python -m rv_sim list
  python -m rv_sim generate --dist normal_bm -n 10000 --seed 1 [--base randu] [--csv out.csv] [--plot fig.png]
  python -m rv_sim all --out results          # повний прогін для пояснювальної записки
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
from scipy import stats

from . import plots
from .base_generator import LehmerGenerator
from .distributions import CountingGenerator
from .experiment import anova_methods, full_factorial, make_seed
from .models import build_models
from .stats_tests import chi2_continuous, chi2_discrete, kolmogorov, moments


def analyse(model, x):
    mo = moments(x)
    res = {
        "key": model.key, "title": model.title, "method": model.method, "params": model.params,
        "n": mo.n, "M_theor": model.mean, "M_est": mo.mean, "D_theor": model.var, "D_est": mo.var,
        "dM_pct": 100 * abs(mo.mean - model.mean) / (abs(model.mean) if model.mean else 1.0),
        "dD_pct": 100 * abs(mo.var - model.var) / model.var,
        "skew": mo.skew, "kurt": mo.kurt,
    }
    if model.kind == "cont":
        ch = chi2_continuous(x, model.cdf)
        ks = kolmogorov(x, model.cdf)
        res.update(ks_D=ks.D, ks_lam=ks.lam, ks_crit=ks.crit_lam, ks_p=ks.p_value, ks_ok=ks.accepted)
    else:
        vals, pr = model.support
        ch = chi2_discrete(x, vals, pr)
    res.update(chi2=ch.chi2, chi2_df=ch.df, chi2_crit=ch.crit, chi2_p=ch.p_value, chi2_ok=ch.accepted)
    return res


def print_result(r):
    print(f"\n=== {r['title']} | метод: {r['method']} | {r['params']} | N = {r['n']}")
    print(f"  M[X]: теор = {r['M_theor']:.4f}  оцінка = {r['M_est']:.4f}  (δ = {r['dM_pct']:.2f} %)")
    print(f"  D[X]: теор = {r['D_theor']:.4f}  оцінка = {r['D_est']:.4f}  (δ = {r['dD_pct']:.2f} %)")
    print(f"  асиметрія = {r['skew']:.4f}, ексцес = {r['kurt']:.4f}")
    v = "приймається" if r["chi2_ok"] else "ВІДХИЛЯЄТЬСЯ"
    print(f"  χ² = {r['chi2']:.3f}, ν = {r['chi2_df']}, χ²кр = {r['chi2_crit']:.3f}, p = {r['chi2_p']:.3f} -> H0 {v}")
    if "ks_D" in r:
        v = "приймається" if r["ks_ok"] else "ВІДХИЛЯЄТЬСЯ"
        print(f"  Колмогоров: D = {r['ks_D']:.5f}, λ = {r['ks_lam']:.3f}, λкр = {r['ks_crit']:.3f}, "
              f"p = {r['ks_p']:.3f} -> H0 {v}")


def cmd_list(_):
    for k, m in build_models().items():
        print(f"{k:14s} {m.title:32s} {m.method:24s} {m.params}")


def cmd_generate(a):
    models = build_models()
    if a.dist not in models:
        sys.exit(f"Невідомий розподіл {a.dist}. Див. 'python -m rv_sim list'")
    m = models[a.dist]
    g = CountingGenerator(LehmerGenerator(a.seed, a.base))
    t0 = time.perf_counter()
    x = m.sampler(g, a.n)
    dt = time.perf_counter() - t0
    print_result(analyse(m, x))
    print(f"  використано базових чисел: {g.used} ({g.used / a.n:.3f} на одне значення), час {dt * 1e3:.1f} мс")
    if a.csv:
        np.savetxt(a.csv, x, fmt="%.10g")
        print(f"  вибірку збережено у {a.csv}")
    if a.plot:
        fig, ax = plots.plt.subplots(figsize=(6, 3.6))
        (plots.hist_vs_pdf if m.kind == "cont" else plots.pmf_compare)(ax, x, m)
        ax.legend(fontsize=8)
        fig.savefig(a.plot)
        print(f"  графік збережено у {a.plot}")


def cmd_all(a):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    models = build_models()
    N = a.n
    R = {"N": N, "seed": a.seed}

    # ---------- 1. Перевірка БГВЧ ----------
    g_pm = LehmerGenerator(a.seed, "park_miller")
    first = [g_pm.next_int() for _ in range(5)]
    g_pm = LehmerGenerator(a.seed, "park_miller")
    u = g_pm.random(N)
    g_chk = LehmerGenerator(a.seed, "park_miller")
    blk_ok = bool(np.allclose(u[:2000], [g_chk.random_scalar() for _ in range(2000)], rtol=0, atol=0))
    um = moments(u)
    ch_u = chi2_continuous(u, lambda t: np.clip(t, 0, 1), k=20)
    ks_u = kolmogorov(u, lambda t: np.clip(t, 0, 1))
    corr1 = float(np.corrcoef(u[:-1], u[1:])[0, 1])
    # перевірка: z_10000 при seed = 1 має дорівнювати 1043618065 (Park & Miller, 1988)
    g1 = LehmerGenerator(1, "park_miller")
    for _ in range(10000):
        z = g1.next_int()
    R["base"] = {"first_ints": first, "block_equals_scalar": blk_ok, "z10000_seed1": z,
                 "mean": um.mean, "var": um.var, "chi2": ch_u.chi2, "chi2_df": ch_u.df, "chi2_crit": ch_u.crit,
                 "ks_lam": ks_u.lam, "ks_crit": ks_u.crit_lam, "corr1": corr1}
    # RANDU: тривимірна площинна структура
    ur = LehmerGenerator(a.seed, "randu").random(30000)
    up = LehmerGenerator(a.seed, "park_miller").random(30000)
    # для RANDU: u[i+2] - 6u[i+1] + 9u[i] — завжди ціле число (трійки лежать на 15 площинах)
    w = 9 * ur[:-2] - 6 * ur[1:-1] + ur[2:]
    R["base"]["randu_identity_max"] = float(np.max(np.abs(w - np.round(w))))
    R["base"]["randu_planes"] = int(np.unique(np.round(w)).size)
    plots.randu_planes(ur[:9000], up[:9000], out / "fig_randu.png")

    # ---------- 2. Генерування всіх розподілів ----------
    samples, res = {}, []
    for k, m in models.items():
        g = CountingGenerator(LehmerGenerator(a.seed, "park_miller"))
        t0 = time.perf_counter()
        x = m.sampler(g, N)
        dt = time.perf_counter() - t0
        r = analyse(m, x)
        r["u_per_value"] = g.used / N
        r["time_ms"] = dt * 1e3
        samples[k] = x
        res.append(r)
        print_result(r)
    R["dists"] = res
    np.savetxt(out / "sample_normal_bm_first50.txt", samples["normal_bm"][:50], fmt="%.6f")

    plots.grid_continuous(samples, models, out / "fig_cont.png")
    plots.grid_discrete(samples, models, out / "fig_disc.png")
    nb = models["normal_bm"]
    ks = kolmogorov(samples["normal_bm"][:500], nb.cdf)
    plots.ecdf_plot(samples["normal_bm"][:500], nb.cdf, ks.D, out / "fig_ecdf.png",
                    "Нормальний розподіл N(10; 2), метод Бокса–Мюллера, N = 500")
    big_bm = models["normal_bm"].sampler(LehmerGenerator(a.seed, "park_miller"), 10 ** 6)
    big_clt = models["normal_clt"].sampler(LehmerGenerator(a.seed, "park_miller"), 10 ** 6)
    plots.tails_plot(big_bm, big_clt, nb.cdf, out / "fig_tails.png")
    R["tails"] = {thr: {"bm": float((np.abs(big_bm - 10) / 2 > thr).mean()),
                        "clt": float((np.abs(big_clt - 10) / 2 > thr).mean()),
                        "theor": float(2 * stats.norm.sf(thr))} for thr in (2.0, 3.0, 4.0, 4.5)}
    R["kurt_big"] = {"bm": moments(big_bm).kurt, "clt": moments(big_clt).kurt}

    # χ²-таблиця для звіту (нормальний, Бокса–Мюллера)
    ch = chi2_continuous(samples["normal_bm"], nb.cdf)
    R["chi_table_bm"] = {"edges": ch.edges.tolist(), "obs": ch.observed.tolist(), "exp": ch.expected.tolist(),
                         "chi2": ch.chi2, "df": ch.df, "crit": ch.crit}

    # ---------- 2a. Чутливість до параметрів (верифікація: зміна входу -> зміна виходу) ----------
    from . import distributions as dd
    sens = []
    cases = [
        ("Експоненціальний", "λ = 0,5", lambda g: dd.exponential(g, N, 0.5), 2.0, 4.0),
        ("Експоненціальний", "λ = 1", lambda g: dd.exponential(g, N, 1.0), 1.0, 1.0),
        ("Експоненціальний", "λ = 2", lambda g: dd.exponential(g, N, 2.0), 0.5, 0.25),
        ("Нормальний (Бокса–Мюллера)", "μ = 10, σ = 1", lambda g: dd.normal_box_muller(g, N, 10, 1), 10.0, 1.0),
        ("Нормальний (Бокса–Мюллера)", "μ = 10, σ = 2", lambda g: dd.normal_box_muller(g, N, 10, 2), 10.0, 4.0),
        ("Нормальний (Бокса–Мюллера)", "μ = 20, σ = 4", lambda g: dd.normal_box_muller(g, N, 20, 4), 20.0, 16.0),
        ("Пуассона (добутків)", "λ = 1", lambda g: dd.poisson_product(g, N, 1.0), 1.0, 1.0),
        ("Пуассона (добутків)", "λ = 3", lambda g: dd.poisson_product(g, N, 3.0), 3.0, 3.0),
        ("Пуассона (добутків)", "λ = 10", lambda g: dd.poisson_product(g, N, 10.0), 10.0, 10.0),
    ]
    print("\nЧутливість до параметрів (N = %d):" % N)
    for law, par, fn, mt, dt in cases:
        x = fn(LehmerGenerator(a.seed, "park_miller"))
        mo = moments(x)
        sens.append({"law": law, "par": par, "M": mt, "M_est": mo.mean, "D": dt, "D_est": mo.var})
        print(f"  {law:28s} {par:16s} M = {mt:7.3f}  M* = {mo.mean:7.3f}   D = {dt:7.3f}  D* = {mo.var:7.3f}")
    R["sens"] = sens

    # ---------- 3. Збіжність оцінок ----------
    ns = [100, 300, 1000, 3000, 10000, 30000, 100000, 300000]
    em, ev = [], []
    E = models["exponential"]
    for n in ns:
        dm, dv = [], []
        for r_ in range(30):
            x = E.sampler(LehmerGenerator(make_seed(1000, n, r_), "park_miller"), n)
            dm.append(abs(x.mean() - E.mean) / E.mean * 100)
            dv.append(abs(x.var(ddof=1) - E.var) / E.var * 100)
        em.append(float(np.mean(dm)))
        ev.append(float(np.mean(dv)))
    R["convergence"] = {"ns": ns, "rel_mean": em, "rel_var": ev}
    plots.convergence(ns, em, ev, out / "fig_conv.png")

    # ---------- 4. Швидкодія ----------
    perf = {}
    for k in ["exponential", "normal_bm", "normal_polar", "normal_clt", "erlang", "rejection", "poisson"]:
        m = models[k]
        best = 1e9
        for rep in range(3):
            g = CountingGenerator(LehmerGenerator(5 + rep, "park_miller"))
            t0 = time.perf_counter()
            m.sampler(g, 10 ** 6)
            best = min(best, time.perf_counter() - t0)
        perf[k] = {"sec_per_1e6": best, "u_per_value": g.used / 10 ** 6}
    R["perf"] = perf

    # ---------- 5. Факторний експеримент ----------
    ffe = full_factorial(m=a.reps)
    R["ffe"] = {
        "plan": ffe.plan.tolist(), "Y": ffe.Y.tolist(), "ymean": ffe.ymean.tolist(), "s2": ffe.s2.tolist(),
        "G": ffe.G, "G_crit": ffe.G_crit, "b": ffe.b.tolist(), "names": ffe.names, "s_b": ffe.s_b,
        "t": ffe.t.tolist(), "t_crit": ffe.t_crit, "sig": ffe.significant.tolist(), "y_hat": ffe.y_hat.tolist(),
        "s2_ad": ffe.s2_ad, "F": ffe.F, "F_crit": ffe.F_crit, "df_ad": ffe.df_ad, "m": ffe.m,
        "s2_repr": float(ffe.s2.mean()),
    }
    plots.main_effects(ffe, out / "fig_effects.png")
    plots.interaction_plot(ffe, out / "fig_inter.png")
    print("\nПФЕ 2^3: b =", np.round(ffe.b, 4), " t =", np.round(ffe.t, 2), " tкр =", round(ffe.t_crit, 3))
    print(f"  Кохрен G = {ffe.G:.4f} (Gкр = {ffe.G_crit:.4f});  Фішер F = {ffe.F:.3f} (Fкр = {ffe.F_crit:.3f})")

    # ---------- 6. Дисперсійний аналіз ----------
    an = anova_methods()
    R["anova"] = {"groups": {k: v.tolist() for k, v in an.groups.items()}, "means": an.means,
                  "SSb": an.SS_between, "SSw": an.SS_within, "df_b": an.df_b, "df_w": an.df_w,
                  "F": an.F, "F_crit": an.F_crit, "p": an.p}
    print(f"\nANOVA: F = {an.F:.3f}, Fкр = {an.F_crit:.3f}, p = {an.p:.4g}, середні = { {k: round(float(v), 4) for k, v in an.means.items()} }")

    with open(out / "results.json", "w", encoding="utf-8") as f:
        json.dump(R, f, ensure_ascii=False, indent=1, default=float)
    print(f"\nУсі результати збережено в {out}")


def main(argv=None):
    p = argparse.ArgumentParser(prog="rv_sim", description="Моделювання випадкових величин із заданим законом розподілу")
    sp = p.add_subparsers(dest="cmd", required=True)
    sp.add_parser("list", help="перелік доступних розподілів").set_defaults(func=cmd_list)
    g = sp.add_parser("generate", help="згенерувати вибірку та перевірити закон розподілу")
    g.add_argument("--dist", required=True)
    g.add_argument("-n", type=int, default=10000)
    g.add_argument("--seed", type=int, default=12345)
    g.add_argument("--base", choices=["park_miller", "randu"], default="park_miller")
    g.add_argument("--csv")
    g.add_argument("--plot")
    g.set_defaults(func=cmd_generate)
    al = sp.add_parser("all", help="повний прогін моделі для пояснювальної записки")
    al.add_argument("--out", default="results")
    al.add_argument("-n", type=int, default=10000)
    al.add_argument("--seed", type=int, default=12345)
    al.add_argument("--reps", type=int, default=10)
    al.set_defaults(func=cmd_all)
    a = p.parse_args(argv)
    a.func(a)


if __name__ == "__main__":
    main()
