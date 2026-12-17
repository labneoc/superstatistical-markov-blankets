# -----------------------------------------------------------------------------
# Shared precision fluctuations break Markov blankets: superstatistics links
# nonadditive entropy to the free energy principle -- code accompanying the paper.
#
# Author:      Bruno Duarte Gomes <brunodgomes@ufpa.br>
# Affiliation: Laboratório de Neurofisiologia Eduardo Oswaldo Cruz, Instituto de
#              Ciências Biológicas, and Laboratório de Simulação e Biologia
#              Computacional, Centro de Computação de Alto Desempenho e
#              Inteligência Artificial, Universidade Federal do Pará (UFPA),
#              Belém, PA, Brazil
# Repository:  https://github.com/labneoc/superstatistical-markov-blankets
# Licence:     MIT (see LICENSE). Copyright (c) 2026 Bruno Duarte Gomes
# -----------------------------------------------------------------------------
"""Build the four figures of the paper from the stored results and from short,
seeded computations. Run from the repository root:

    python figures/make_figures.py

Outputs: figures/fig1.png ... fig4.png (600 dpi) and figures/fig2_mc.txt.
Runtime on a 2-core laptop: about 3 minutes (most of it in figure 1b and 2).
"""
import json, os, re, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle, FancyArrowPatch
from scipy.special import gammaln
from scipy.stats import t as student_t, norm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "code"))
from sims import C_closed, simulate  # noqa: E402
from small_eps_theory import slope as linear_slope  # noqa: E402

OUT = os.path.join(ROOT, "figures")
RES = os.path.join(ROOT, "results")

# Validated categorical slots (light surface), used in fixed order.
C1, C2, C3, C4 = "#257de0", "#f47230", "#00b894", "#f2a600"
INK, INK2, GRID = "#191919", "#666666", "#d9d9d9"

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Liberation Serif", "Times New Roman", "TeX Gyre Termes", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 7.5,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
    "lines.linewidth": 1.6, "legend.frameon": False, "savefig.dpi": 600,
})
A1 = np.array([[1., -1, 0], [-1, 3, -1], [0, -1, 1]])


def read(path):
    """Read a stored result file; tolerant of files saved with a non-UTF-8 code page."""
    with open(path, "rb") as fh:
        return fh.read().decode("utf-8", errors="replace")


def label(ax, s):
    ax.text(-0.16, 1.04, f"({s})", transform=ax.transAxes, fontstyle="italic", fontsize=10, color=INK)


# ---------------------------------------------------------------- exact-density MC of the leak
def logt(x, Sinv, logdet, nu):
    """log density of a centred multivariate t (scale matrix S, inverse Sinv)."""
    n = x.shape[1]
    m = np.einsum("ij,jk,ik->i", x, Sinv, x)
    return (gammaln((nu + n) / 2) - gammaln(nu / 2) - 0.5 * n * np.log(nu * np.pi)
            - 0.5 * logdet - 0.5 * (nu + n) * np.log1p(m / nu))


def cmi_exact_mc(k, dims=(1, 1, 1), n=200_000, seed=0):
    """CMI(mu;eta|b) by Monte Carlo over exact multivariate-t densities.
    A random sparse precision (A_mu,eta = 0) is drawn; the result must not depend on it."""
    rng = np.random.default_rng(seed)
    dm, db, de = dims
    d = dm + db + de
    while True:
        B = rng.standard_normal((d, d)); A = B @ B.T + d * np.eye(d)
        A[:dm, dm + db:] = 0; A[dm + db:, :dm] = 0
        if np.all(np.linalg.eigvalsh(A) > 0):
            break
    S = np.linalg.inv(A); nu = 2 * k
    beta = rng.gamma(k, 1 / k, n)
    x = (rng.standard_normal((n, d)) @ np.linalg.cholesky(S).T) / np.sqrt(beta)[:, None]
    def lp(idx):
        Ss = S[np.ix_(idx, idx)]
        return logt(x[:, idx], np.linalg.inv(Ss), np.linalg.slogdet(Ss)[1], nu)
    im, ib, ie = list(range(dm)), list(range(dm, dm + db)), list(range(dm + db, d))
    v = lp(im + ib + ie) + lp(ib) - lp(im + ib) - lp(ie + ib)
    return v.mean(), v.std() / np.sqrt(n)


# ---------------------------------------------------------------- figure 1
def fig1():
    fig = plt.figure(figsize=(6.7, 2.55))
    ax = fig.add_axes([0.0, 0.02, 0.47, 0.92]); ax.set_xlim(0, 10); ax.set_ylim(0, 6); ax.set_aspect("equal", adjustable="datalim"); ax.axis("off")
    label(ax, "a"); ax.texts[-1].set_position((0.02, 1.0))
    xs = {"mu": 1.6, "b": 5.0, "eta": 8.4}
    names = {"mu": r"internal $\mu$", "b": r"blanket $b$", "eta": r"external $\eta$"}
    for key, xc in xs.items():
        ax.add_patch(Circle((xc, 2.2), 0.75, fc="white", ec=C1, lw=1.6))
        ax.text(xc, 2.2, {"mu": r"$\mu$", "b": r"$b$", "eta": r"$\eta$"}[key], ha="center", va="center", fontsize=12)
        ax.text(xc, 0.95, names[key], ha="center", va="center", fontsize=8, color=INK2)
    for a, b in [(xs["mu"], xs["b"]), (xs["b"], xs["eta"])]:
        ax.plot([a + 0.8, b - 0.8], [2.2, 2.2], color=INK2, lw=1.2)
    ax.text(5.0, -0.55, r"couplings: $A_{\mu b},A_{b\eta}\neq 0$, $A_{\mu\eta}=0$", ha="center", fontsize=8, color=INK2)
    ax.add_patch(FancyBboxPatch((2.2, 4.35), 5.6, 1.15, boxstyle="round,pad=0.08", fc="#fff4ea", ec=C2, lw=1.4))
    ax.text(5.0, 4.93, r"shared precision $\beta_t\sim$ Gamma$(k,k)$", ha="center", va="center", fontsize=8.5)
    for xc in xs.values():
        ax.add_patch(FancyArrowPatch((5.0, 4.3), (xc, 3.0), arrowstyle="-|>", mutation_scale=8,
                                     color=C2, lw=1.0, connectionstyle="arc3,rad=0.0", linestyle=(0, (3, 2))))
    ax.text(5.0, -1.35, r"$dx=-(\gamma I-Q)Ax\,dt+\sqrt{2\gamma/\beta_t}\,dW_t$", ha="center", fontsize=8.5)

    # (b) stationary marginal of mu from the full SDE at eps = 0.03, k = 1.5
    k = 1.5; nu = 2 * k
    x, _, _ = simulate(A1, k, 0.03, 60_000, np.random.default_rng(20261216))
    s = np.sqrt(np.linalg.inv(A1)[0, 0])
    z = x[:, 0] / s
    ax2 = fig.add_axes([0.585, 0.19, 0.39, 0.72]); label(ax2, "b")
    bins = np.linspace(-12, 12, 97)
    hcount, e = np.histogram(z, bins=bins, density=True)
    cen = 0.5 * (e[1:] + e[:-1]); ok = hcount > 0
    ax2.plot(cen[ok], hcount[ok], "o", ms=3.2, mfc="white", mec=INK2, mew=0.8, label="simulation, $\\varepsilon=0.03$")
    zz = np.linspace(-12, 12, 600)
    ax2.plot(zz, student_t.pdf(zz, df=nu), color=C1, label=r"$q$-Gaussian, $q_1=1+2/(2k+1)=1.5$")
    ax2.plot(zz, norm.pdf(zz), color=C2, ls="--", label=r"Gaussian ($k\to\infty$)")
    ax2.set_yscale("log"); ax2.set_ylim(1e-5, 30); ax2.set_xlim(-12, 12)
    ax2.set_xlabel(r"internal state $\mu/\sqrt{(A^{-1})_{\mu\mu}}$"); ax2.set_ylabel("density")
    ax2.legend(loc="upper left", fontsize=6.8)
    fig.savefig(os.path.join(OUT, "fig1.png")); plt.close(fig)


# ---------------------------------------------------------------- figure 2
def fig2():
    ks = [0.75, 1.0, 1.5, 2.0, 3.0, 5.0, 8.0]
    dims_list = [((1, 1, 1), C1, r"$(d_\mu,d_b,d_\eta)=(1,1,1)$"),
                 ((2, 1, 2), C2, r"$(2,1,2)$"),
                 ((1, 2, 1), C3, r"$(1,2,1)$")]
    lines = ["k  dims  closed  MC  MC_se   (n=200000 per point, seed = 1000*i+j)"]
    fig, axs = plt.subplots(1, 2, figsize=(6.7, 2.6), gridspec_kw={"wspace": 0.38})
    ax = axs[0]; label(ax, "a")
    kk = np.geomspace(0.5, 20, 200)
    for i, (dims, col, lab) in enumerate(dims_list):
        ax.plot(kk, [C_closed(2 * k, dims[0], dims[2], dims[1]) for k in kk], color=col, label=lab)
        for j, k in enumerate(ks):
            m, se = cmi_exact_mc(k, dims, seed=1000 * i + j)
            cf = C_closed(2 * k, dims[0], dims[2], dims[1])
            lines.append(f"{k:<4} {dims}  {cf:.5f}  {m:.5f}  {se:.5f}")
            ax.plot(k, m, "o", ms=4.2, mfc="white", mec=col, mew=1.2)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel(r"precision shape $k$  ($\nu=2k$)"); ax.set_ylabel(r"CMI$(\mu;\eta\mid b)$ (nats)")
    ax.set_xticks([0.5, 1, 2, 5, 10, 20]); ax.set_xticklabels(["0.5", "1", "2", "5", "10", "20"])
    ax.legend(loc="lower left", fontsize=7)
    ax = axs[1]; label(ax, "b")
    nus = np.geomspace(1, 60, 200)
    exact = np.array([C_closed(n) for n in nus])
    ax.plot(nus, exact * nus ** 2, color=C1, label=r"exact $\times\,\nu^2$")
    ax.axhline(0.5, color=C2, ls="--", lw=1.2, label=r"asymptote $d_\mu d_\eta/2$")
    ax.set_xscale("log"); ax.set_xlabel(r"degrees of freedom $\nu=2k$"); ax.set_ylabel(r"$\nu^2\,$CMI (nats)")
    ax.set_ylim(0, 0.55); ax.legend(loc="lower right", fontsize=7)
    fig.subplots_adjust(left=0.09, right=0.98, bottom=0.17, top=0.93)
    fig.savefig(os.path.join(OUT, "fig2.png")); plt.close(fig)
    open(os.path.join(OUT, "fig2_mc.txt"), "w", encoding="utf-8").write("\n".join(lines) + "\n")


# ---------------------------------------------------------------- figure 3
def fig3():
    rows = [json.loads(l) for l in open(os.path.join(RES, "scan_temp.jsonl"), encoding="utf-8")]
    def series(A, k, key):
        r = sorted([x for x in rows if x["A"] == A and x["k"] == k and x["eps"] > 0], key=lambda x: x["eps"])
        e = np.array([x["eps"] for x in r]); v = np.array([np.mean(x[key]) for x in r])
        sd = np.array([np.std(x[key]) for x in r]); return e, v, sd
    A2 = np.array([[1., -.3, 0], [-.3, 1.5, -.3], [0, -.3, 1]])
    slope = {(a, k): linear_slope({"A1": A1, "A2": A2}[a], k)[0] for a, k in (("A1", 1.5), ("A1", 3.0), ("A2", 1.5))}
    fig, axs = plt.subplots(1, 2, figsize=(6.7, 2.7), gridspec_kw={"wspace": 0.36})
    ax = axs[0]; label(ax, "a")
    for (A, k), col, lab in [(("A1", 1.5), C1, r"strong coupling, $k=1.5$"),
                             (("A1", 3.0), C2, r"strong coupling, $k=3$"),
                             (("A2", 1.5), C3, r"weak coupling, $k=1.5$")]:
        e, v, _ = series(A, k, "cpath")
        ax.plot(e, v, "o", ms=4.2, mfc="white", mec=col, mew=1.2)
        ee = np.geomspace(0.01, 3, 50)
        ax.plot(ee, slope[(A, k)] * ee, color=col, lw=1.3, label=lab)
    # heavy regime, strong coupling (regime_and_proxy.txt)
    eh = np.array([0.01, 0.03, 0.1, 0.3])
    txt = read(os.path.join(RES, "regime_and_proxy.txt"))
    m = re.search(r"k=0\.75: cpath=\[([^\]]*)\]\s+log-log slope=([0-9.]+)", txt)
    heavy = [float(v) for v in m.group(1).split()]
    ax.plot(eh, heavy, "s", ms=3.6, color=C4, label=rf"$k=0.75$ (slope {m.group(2)})")
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(0.008, 40); ax.set_ylim(1e-5, 8)
    ax.set_xlabel(r"timescale ratio $\varepsilon=\tau_x/\tau$")
    ax.set_ylabel(r"CMI$(\mu;\eta\mid b,\beta_{\leq t})$ (nats)")
    ax.legend(loc="upper left", fontsize=6.8)
    ax = axs[1]; label(ax, "b")
    tot = {"A1": [], "A2": []}
    for l in read(os.path.join(RES, "exact_bank.txt")).splitlines():
        m = re.match(r"(A[12]) eps=\s*([0-9.]+): total CMI ([0-9.]+)\D+([0-9.]+)", l)
        if m:
            tot[m.group(1)].append((float(m.group(2)), float(m.group(3)), float(m.group(4))))
    Cnu = C_closed(3.0)
    for A, col, lab in [("A1", C1, "strong coupling"), ("A2", C3, "weak coupling")]:
        a = np.array(tot[A]); x0 = np.r_[0.01, a[:, 0]]; y0 = np.r_[Cnu, a[:, 1]]; s0 = np.r_[0, a[:, 2]]
        ax.errorbar(x0, y0, yerr=s0, color=col, marker="o", ms=4, mfc="white", mew=1.2, lw=1.3, capsize=0, label=lab)
    ax.axhline(Cnu, color=INK2, ls=":", lw=1.0)
    ax.text(0.011, 0.037, r"dotted: adiabatic value $C_\nu=0.0256$", fontsize=7, color=INK2, ha="left")
    ax.set_xscale("log"); ax.set_xlim(0.008, 40); ax.set_ylim(0, 0.04)
    ax.set_xlabel(r"timescale ratio $\varepsilon$"); ax.set_ylabel(r"total CMI$(\mu;\eta\mid b)$ (nats)")
    ax.legend(loc="lower left", fontsize=7)
    fig.subplots_adjust(left=0.09, right=0.98, bottom=0.17, top=0.93)
    fig.savefig(os.path.join(OUT, "fig3.png")); plt.close(fig)


# ---------------------------------------------------------------- figure 4
def fig4():
    fig, axs = plt.subplots(1, 2, figsize=(6.7, 2.7), gridspec_kw={"wspace": 0.4, "width_ratios": [1, 1.15]})
    ax = axs[0]; label(ax, "a")
    # extra_tests.txt: (b) Gamma(4) vs log-normal; (c) local precision, k = 1.5 and 3
    cats = [r"shared Gamma" "\n" r"$k=1.5$", r"local Gamma" "\n" r"$k=1.5$, given all $\beta$",
            r"shared Gamma" "\n" r"$k=4$", r"shared log-normal" "\n" r"matched kurtosis"]
    txt = read(os.path.join(RES, "extra_tests.txt"))
    local = float(re.search(r"k=1\.5: CMI\(mu;eta\|b\) kNN [0-9.]+\s+exact CMI\(mu;eta\|b, all betas\) ([0-9.]+)", txt).group(1))
    lognormal = float(re.search(r"log-normal\s*: .*?CMI MC ([0-9.]+)", txt).group(1))
    vals = [C_closed(3.0), local, C_closed(8.0), lognormal]
    cols = [C1, C2, C1, C3]
    yy = np.arange(len(cats))[::-1]
    ax.barh(yy, vals, height=0.55, color=cols, edgecolor="white", linewidth=2)
    for y, v in zip(yy, vals):
        ax.text(v + 0.002, y, f"{v:.4f}", va="center", fontsize=7.5, color=INK)
    ax.set_yticks(yy); ax.set_yticklabels(cats, fontsize=7)
    ax.set_xlabel(r"CMI$(\mu;\eta\mid b)$ (nats)"); ax.set_xlim(0, 0.125)
    ax = axs[1]; label(ax, "b")
    e = np.linspace(0, 12, 600)
    for k, col in [(1.0, C1), (1.5, C2), (3.0, C3)]:
        w = (2 * k + 1) / (2 * k + e ** 2)
        ax.plot(e, w * e, color=col, label=rf"$k={k:g}$")
        ax.plot([np.sqrt(2 * k)], [np.sqrt(2 * k) * (2 * k + 1) / (4 * k)], "o", ms=4, color=col)
    ax.plot(e, e, color=INK2, ls="--", lw=1.1, label=r"Gaussian, $k\to\infty$")
    ax.set_ylim(0, 3.2); ax.set_xlim(0, 12)
    ax.set_xlabel(r"prediction error $\epsilon/\sigma$"); ax.set_ylabel(r"influence $w(\epsilon)\,\epsilon/\sigma$")
    ax.legend(loc="upper right", fontsize=7)
    fig.subplots_adjust(left=0.2, right=0.98, bottom=0.17, top=0.93)
    fig.savefig(os.path.join(OUT, "fig4.png")); plt.close(fig)


if __name__ == "__main__":
    which = sys.argv[1:] or ["1", "2", "3", "4"]
    for w in which:
        {"1": fig1, "2": fig2, "3": fig3, "4": fig4}[w]()
        print("figure", w, "done")
