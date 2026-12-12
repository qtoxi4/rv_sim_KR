"""Побудова графіків для аналізу результатів моделювання."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

plt.rcParams.update({
    "font.family": "DejaVu Serif",
    "font.size": 10,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "savefig.dpi": 200,
    "savefig.bbox": "tight",
})
BAR = "#9db8d9"
LINE = "#b22222"


def hist_vs_pdf(ax, x, model, bins=40):
    ax.hist(x, bins=bins, density=True, color=BAR, edgecolor="#4a6fa5", linewidth=0.4,
            label="гістограма")
    lo, hi = np.percentile(x, [0.05, 99.95])
    t = np.linspace(lo, hi, 400)
    ax.plot(t, model.pdf(t), color=LINE, lw=1.6, label="теоретична f(x)")
    ax.set_title(f"{model.title}\n({model.method})", fontsize=9)


def pmf_compare(ax, x, model):
    vals, pr = model.support
    freq = np.array([(x == v).mean() for v in vals])
    freq[-1] += (x > vals[-1]).mean()
    w = 0.38
    ax.bar(vals - w / 2, freq, width=w, color=BAR, edgecolor="#4a6fa5", label="частоти")
    ax.bar(vals + w / 2, pr, width=w, color="#e8a0a0", edgecolor=LINE, label="ймовірності")
    ax.set_title(f"{model.title}\n({model.method}, {model.params})", fontsize=9)


def grid_continuous(samples, models, path):
    keys = [k for k in samples if models[k].kind == "cont"]
    cols = 3
    rows = int(np.ceil(len(keys) / cols))
    fig, axs = plt.subplots(rows, cols, figsize=(10, 3.0 * rows))
    for ax, k in zip(axs.flat, keys):
        hist_vs_pdf(ax, samples[k], models[k])
    for ax in list(axs.flat)[len(keys):]:
        ax.axis("off")
    axs.flat[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def grid_discrete(samples, models, path):
    keys = [k for k in samples if models[k].kind == "disc"]
    fig, axs = plt.subplots(2, 2, figsize=(10, 6.4))
    for ax, k in zip(axs.flat, keys):
        pmf_compare(ax, samples[k], models[k])
    axs.flat[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def ecdf_plot(x, cdf, D, path, title):
    xs = np.sort(x)
    n = xs.size
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.step(xs, np.arange(1, n + 1) / n, where="post", color="#4a6fa5", lw=1.0, label="емпірична $F_n(x)$")
    ax.plot(xs, cdf(xs), color=LINE, lw=1.2, ls="--", label="теоретична $F(x)$")
    i = np.argmax(np.abs(np.arange(1, n + 1) / n - cdf(xs)))
    ax.vlines(xs[i], cdf(xs[i]), (i + 1) / n, color="k", lw=2, label=f"$D_n$ = {D:.4f}")
    ax.set_title(title, fontsize=10)
    ax.set_xlabel("x")
    ax.set_ylabel("F(x)")
    ax.legend(fontsize=8)
    fig.savefig(path)
    plt.close(fig)


def randu_planes(u_randu, u_pm, path):
    """Проєкція трійок (u_i, u_{i+1}, u_{i+2}) на площину, що містить вектор
    нормалі n = (9, -6, 1): для RANDU точки зосереджуються на 15 паралельних
    площинах 9u_i - 6u_{i+1} + u_{i+2} = k, що видно як вертикальні смуги."""
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for ax, (u, ttl) in zip(axs, [(u_randu, "RANDU (a = 65539, m = 2³¹)"),
                                   (u_pm, "Парка–Міллера (a = 16807, m = 2³¹−1)")]):
        s = 9 * u[:-2] - 6 * u[1:-1] + u[2:]
        t = 2 * u[:-2] + 3 * u[1:-1]
        ax.scatter(s, t, s=0.3, c="#4a6fa5", alpha=0.5)
        ax.set_title(ttl, fontsize=9)
        ax.set_xlabel("$9u_i - 6u_{i+1} + u_{i+2}$")
    axs[0].set_ylabel("$2u_i + 3u_{i+1}$")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def convergence(ns, rel_mean, rel_var, path):
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.loglog(ns, rel_mean, "o-", color="#4a6fa5", label="відн. похибка M[X], %")
    ax.loglog(ns, rel_var, "s-", color=LINE, label="відн. похибка D[X], %")
    ref = rel_var[0] * np.sqrt(ns[0] / np.asarray(ns))
    ax.loglog(ns, ref, "k:", label=r"$\sim 1/\sqrt{N}$")
    ax.set_xlabel("обсяг вибірки N")
    ax.set_ylabel("похибка, %")
    ax.legend(fontsize=8)
    fig.savefig(path)
    plt.close(fig)


def main_effects(ffe, path):
    fig, axs = plt.subplots(1, 3, figsize=(10, 3.2), sharey=True)
    labels = [("X1: обсяг N", "1000", "20000"), ("X2: метод", "ЦГТ-12", "Бокса–Мюллера"),
              ("X3: БГВЧ", "RANDU", "Парка–Міллера")]
    for j, ax in enumerate(axs):
        lo = ffe.ymean[ffe.plan[:, j] == -1].mean()
        hi = ffe.ymean[ffe.plan[:, j] == +1].mean()
        ax.plot([0, 1], [lo, hi], "o-", color="#4a6fa5", lw=2)
        ax.set_xticks([0, 1], [labels[j][1], labels[j][2]])
        ax.set_title(labels[j][0], fontsize=10)
        ax.axhline(0.8687, color=LINE, ls="--", lw=1)
    axs[0].set_ylabel(r"середнє $\lambda=\sqrt{N}D_N$")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def interaction_plot(ffe, path):
    fig, ax = plt.subplots(figsize=(6, 3.4))
    for lvl, name, st in [(-1, "ЦГТ-12", "o-"), (+1, "Бокса–Мюллера", "s--")]:
        ys = [ffe.ymean[(ffe.plan[:, 0] == a) & (ffe.plan[:, 1] == lvl)].mean() for a in (-1, 1)]
        ax.plot([0, 1], ys, st, lw=2, label=name)
    ax.set_xticks([0, 1], ["N = 1000", "N = 20000"])
    ax.set_ylabel(r"середнє $\lambda$")
    ax.legend(title="метод (X2)", fontsize=8)
    fig.savefig(path)
    plt.close(fig)


def tails_plot(x_bm, x_clt, cdf, path):
    fig, ax = plt.subplots(figsize=(7, 3.4))
    for x, name, st in [(x_bm, "Бокса–Мюллера", "-"), (x_clt, "ЦГТ-12", "--")]:
        z = np.sort(np.abs((x - 10) / 2))
        surv = 1 - np.arange(1, z.size + 1) / z.size
        ax.semilogy(z[:-1], surv[:-1], st, lw=1.4, label=name)
    t = np.linspace(0, 5.5, 200)
    from scipy import stats
    ax.semilogy(t, 2 * stats.norm.sf(t), "k:", label="теоретична")
    ax.set_xlabel("|z|")
    ax.set_ylabel("P(|Z| > z)")
    ax.set_ylim(1e-7, 1.1)
    ax.legend(fontsize=8)
    fig.savefig(path)
    plt.close(fig)
