"""All figures of the paper, from the saved runs.

    python make_figures.py            every figure
    python make_figures.py 1 4 7      only the numbered ones

Each figure is written to ../figures/ as fig<nn>_<name>.pdf and .png.
"""
from __future__ import annotations

import json
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Polygon, Rectangle

from paperlib import (A0, A_T, A_V, COLOR, FIGS, G, GREY, INK, LABEL, L_V, MARK, P0, RAMP,
                      RHO0, ROOT, SCHEMES, STYLE, TABLES, V_CRIT_KMH, exact_profile,
                      exact_tube, load, tube_metrics)
from tunnel1d import FVSolver, MoCSolver, cases, run
from tunnel1d.exact import critical_mach, riemann_exact

W1, W2 = 3.54, 6.3            # widths [inch]; W2 is the text width of the manuscript, so that
                              # the lettering is printed at the size set here (7 pt and larger)

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 8.5, "axes.labelsize": 8.5,
    "axes.titlesize": 8.5, "legend.fontsize": 7.5, "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5, "axes.linewidth": 0.6, "lines.linewidth": 1.2,
    "xtick.direction": "in", "ytick.direction": "in", "xtick.major.width": 0.5,
    "ytick.major.width": 0.5, "axes.grid": True, "grid.color": "#d9d9d9",
    "grid.linewidth": 0.4, "legend.frameon": False, "savefig.dpi": 400,
    "figure.dpi": 150, "axes.edgecolor": INK, "text.color": INK,
    "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
    "pdf.fonttype": 42, "axes.axisbelow": True,
})

EXACT = dict(color=INK, lw=0.9, ls="-", zorder=6)      # the exact solution lies on top
# The finite-volume line is the widest and lies beneath the others, so that it stays
# visible where the curves coincide; green and amber are drawn a little heavier
# because they are the lightest of the four colours.
LW = {"hllc": 2.0, "moc-cubic": 1.2, "moc-cubiclim": 1.5, "moc-linear": 1.5}
ZO = {"hllc": 2.0, "moc-cubiclim": 3.0, "moc-linear": 3.1, "moc-cubic": 3.2}
GREYS = ["#c2c2c2", "#a3a3a3", "#858585", "#666666", "#474747", "#191919"]   # light to dark


def save(fig, name):
    FIGS.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGS / f"{name}.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(FIGS / f"{name}.png", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print("wrote", name)


def panel(ax, letter, x=0.02, y=0.96, **kw):
    ax.text(x, y, f"({letter})", transform=ax.transAxes, va="top", ha="left",
            fontsize=8.5, fontweight="bold", **kw)


def line(ax, x, y, sc, **kw):
    kw.setdefault("lw", LW[sc])
    kw.setdefault("zorder", ZO[sc])
    return ax.plot(x, y, color=COLOR[sc], ls=STYLE[sc], label=LABEL[sc], **kw)[0]


def tube_tag(v, sc, dx, fric=False, opt=""):
    return f"tube_v{v:g}{'_fric' if fric else ''}_{sc}_dx{dx:g}" + (f"_{opt}" if opt else "")


# ------------------------------------------------------------------ figure 1
def fig01_methods():
    """Sketch: what each method advances in one time step."""
    level, fill = "#b5b5b5", "#cfd5dd"

    def frame(fig, rect):
        ax = fig.add_axes(rect)
        ax.set_xlim(-0.75, 5.05)
        ax.set_ylim(-1.08, 1.95)
        ax.axis("off")
        return ax

    def title(ax, letter, name, sub):
        ax.text(-0.7, 1.9, f"({letter})", fontweight="bold", va="top", ha="left")
        ax.text(-0.28, 1.9, name, va="top", ha="left")
        ax.text(-0.28, 1.62, sub, va="top", ha="left", fontsize=7.5, color=GREY)

    fig = plt.figure(figsize=(W2, 2.05))

    # (a) method of characteristics: three paths from the old time level to point j
    ax = frame(fig, [0.0, 0.0, 0.49, 1.0])
    title(ax, "a", "Method of characteristics", r"unknowns: $p$, $u$, $\rho$ at grid points")
    for y, lab in ((0.0, "old time"), (1.0, "new time")):
        ax.plot([-0.2, 4.2], [y, y], color=level, lw=0.6, zorder=1)
        ax.text(4.3, y, lab, ha="left", va="center", fontsize=7.5, color=GREY)
    ax.plot([0, 1, 2, 3, 4], [0] * 5, "o", ms=3.6, color=INK, zorder=4)
    ax.plot([0, 1, 3, 4], [1] * 4, "o", ms=3.0, color=level, zorder=4)
    for x, lab in ((1, r"$j-1$"), (2, r"$j$"), (3, r"$j+1$")):
        ax.text(x, 1.16, lab, ha="center", va="bottom", fontsize=7.5, color=GREY)
    # starting points for u = 0.5 a and (u + a) dt = 0.75 dx
    for xf, ls, lab in ((1.25, "-", "wave\n$u+a$"), (1.75, (0, (3, 2)), "air\n$u$"), (2.50, "-", "wave\n$u-a$")):
        xm, ym = xf + 0.56 * (2 - xf), 0.56                  # arrow head part of the way up
        ax.annotate("", xy=(xm, ym), xytext=(xf, 0),
                    arrowprops=dict(arrowstyle="-|>", lw=1.0, ls=ls, color=INK, mutation_scale=7,
                                    shrinkA=2.2, shrinkB=0), zorder=3)
        ax.plot([xm, 2], [ym, 1], color=INK, lw=1.0, ls=ls, zorder=3)
        ax.plot([xf], [0], "o", ms=4.4, mfc="white", mec=INK, mew=0.9, zorder=5)
        ax.text(xf, -0.13, lab, ha="center", va="top", fontsize=7.5, linespacing=1.05)
    ax.plot([2], [1], "o", ms=5.6, color=INK, zorder=6)
    ax.text(2.0, -0.66, "the new values at point $j$ come from old values\n"
            "interpolated at the three open points", ha="center", va="top", fontsize=7.5,
            color=GREY, linespacing=1.15)

    # (b) finite-volume scheme: one cell and what crosses its two faces
    ax = frame(fig, [0.51, 0.0, 0.49, 1.0])
    title(ax, "b", "Finite-volume scheme", "unknowns: mass, momentum and energy of each cell")
    f0, f1 = 1.25, 2.75                                      # the two faces of cell i
    ax.add_patch(Rectangle((f0, 0.0), f1 - f0, 1.0, fc=fill, ec="none", zorder=1))
    for y in (0.0, 1.0):
        ax.plot([-0.2, 4.2], [y, y], color=INK, lw=1.3, zorder=3)
    for x in (f0, f1):
        ax.plot([x, x], [0.0, 1.0], color=INK, lw=0.7, zorder=3)
        ax.text(x, 1.16, "face", ha="center", va="bottom", fontsize=7.5, color=GREY)
        ax.annotate("", xy=(x + 0.36, 0.27), xytext=(x - 0.36, 0.27),
                    arrowprops=dict(arrowstyle="-|>", lw=1.0, color=INK, mutation_scale=7,
                                    shrinkA=0, shrinkB=0), zorder=4)
    ax.text(0.5 * (f0 + f1), 0.66, "mass, momentum\nand energy", ha="center", va="center",
            fontsize=7.5, linespacing=1.1)
    for x, lab in ((0.5, r"cell $i-1$"), (2.0, r"cell $i$"), (3.5, r"cell $i+1$")):
        ax.text(x, -0.13, lab, ha="center", va="top", fontsize=7.5)
    ax.text(2.0, -0.66, "what leaves one cell through a face\nenters the next cell",
            ha="center", va="top", fontsize=7.5, color=GREY, linespacing=1.15)
    save(fig, "fig01_methods")


# ------------------------------------------------------------------ figure 2
def fig02_setup():
    """The configuration and the wave pattern of the choked regime."""
    fig = plt.figure(figsize=(W2, 3.0))
    ax = fig.add_axes([0.03, 0.56, 0.94, 0.42])
    ax.set_axis_off()
    ax.set_xlim(-160, 420)
    ax.set_ylim(-2.7, 2.6)
    r_t, r_v = 1.25, 0.85
    ax.plot([-160, 420], [r_t, r_t], color=INK, lw=1.4)
    ax.plot([-160, 420], [-r_t, -r_t], color=INK, lw=1.4)
    veh = cases.tube().vehicle
    xi = np.linspace(0, L_V, 400)
    rv = r_v * np.sqrt(veh.area_at(xi) / veh.area)
    ax.add_patch(Polygon(np.c_[np.r_[xi, xi[::-1]], np.r_[rv, -rv[::-1]]], closed=True,
                         fc="#d0d6dd", ec=INK, lw=0.8))
    ax.annotate("", xy=(260, 0), xytext=(205, 0), arrowprops=dict(arrowstyle="-|>", lw=0.9, color=INK))
    ax.text(232, 0.18, r"$V(t)$", ha="center", va="bottom")
    ax.text(100, 0, "vehicle, area $A_v(\\xi)$", ha="center", va="center", fontsize=8)
    ax.text(-150, 0, "tunnel, area $A_t$", ha="left", va="center", fontsize=8)
    ax.text(330, 0.0, r"free area $A = A_t - A_v$", ha="center", va="center", fontsize=8)
    for x0, x1, lab in ((0, RAMP, "tail"), (L_V - RAMP, L_V, "nose")):
        ax.plot([x0, x0], [-1.55, -1.3], color=GREY, lw=0.5)
        ax.plot([x1, x1], [-1.55, -1.3], color=GREY, lw=0.5)
        ax.annotate("", xy=(x1, -1.5), xytext=(x0, -1.5),
                    arrowprops=dict(arrowstyle="<->", lw=0.5, color=GREY))
        ax.text(0.5 * (x0 + x1), -1.66, lab, ha="center", va="top", fontsize=7, color=GREY)
    ax.annotate("", xy=(L_V, -2.45), xytext=(0, -2.45), arrowprops=dict(arrowstyle="<->", lw=0.5, color=GREY))
    ax.text(100, -2.38, r"$L_v$", ha="center", va="bottom", fontsize=7.5, color=GREY)
    for name, pos in (("V1", -20), ("V2", 50), ("V3", 150), ("V4", 220)):
        ax.plot([pos], [r_t + 0.17], marker="v", ms=3.5, color=COLOR["hllc"])
        ax.text(pos, r_t + 0.34, name, ha="center", va="bottom", fontsize=7, color=INK)
    ax.text(250, r_t + 0.34, "points moving with the vehicle", ha="left", va="bottom", fontsize=7, color=GREY)
    ax.annotate("", xy=(-60, -1.5), xytext=(-110, -1.5), arrowprops=dict(arrowstyle="-|>", lw=0.6, color=INK))
    ax.text(-115, -1.5, r"$\xi$", ha="right", va="center", fontsize=8)
    ax.text(-158, 2.45, "(a)", fontweight="bold", va="top")

    # (b) wave diagram of the choked regime, to scale for 600 km/h
    ax = fig.add_axes([0.08, 0.10, 0.40, 0.40])
    s = exact_tube(600.0)
    sp, t1 = s["sp"], 10.0
    a2c = A0 * ((s["p2"]) / P0) ** ((G - 1.0) / (2.0 * G))
    tt = np.array([0.0, t1])
    ax.fill_betweenx(tt, tt * sp / 1e3, (tt * sp + L_V) / 1e3, color="#d0d6dd", lw=0)
    ax.plot(tt * s["shock_speed"] / 1e3 + L_V / 1e3, tt, color=INK, lw=1.3)
    ax.plot(tt * s["u2"] / 1e3, tt, color=INK, lw=0.8, ls=(0, (4, 2)))
    for c in np.linspace(-A0, s["u2"] - a2c, 5):
        ax.plot(tt * c / 1e3, tt, color=GREY, lw=0.5)
    ax.set_xlim(-3.8, 4.4)
    ax.set_ylim(0, t1)
    ax.set_xlabel("distance [km]")
    ax.set_ylabel("time [s]")
    ax.grid(False)
    for x, y, txt in ((-3.3, 3.0, "0"), (3.6, 3.0, "0"), (2.75, 8.4, "1"), (0.85, 8.4, "2"),
                      (-1.45, 8.4, "2$'$")):
        ax.text(x, y, txt, ha="center", va="center", fontsize=8.5,
                bbox=dict(boxstyle="circle,pad=0.15", fc="white", ec=INK, lw=0.5))
    ax.text(3.05, 6.2, "shock", rotation=58, ha="center", va="center", fontsize=7)
    ax.text(1.42, 6.3, "vehicle", rotation=78, ha="center", va="center", fontsize=7)
    ax.text(0.33, 5.0, "contact", rotation=90, ha="center", va="center", fontsize=7)
    ax.text(-2.15, 5.3, "rarefaction", rotation=-60, ha="center", va="center", fontsize=7)
    panel(ax, "b", x=-0.20, y=1.06)

    # (c) pressure along the tunnel at one instant (exact)
    ax = fig.add_axes([0.58, 0.10, 0.39, 0.40])
    tnow = 8.0
    x = np.linspace(-3800, 4400, 4000)
    p = np.full_like(x, P0)
    xs = L_V + s["shock_speed"] * tnow
    xt = sp * tnow
    p[(x > xt + L_V) & (x < xs)] = s["p1"]
    inside = (x >= xt - 0.0) & (x <= xt + L_V)
    _, _, pv, _ = exact_profile(600.0, x[inside] - xt)
    p[inside] = pv
    head, tail = -A0 * tnow, (s["u2"] - a2c) * tnow
    p[(x > tail) & (x < xt)] = s["p2"]
    fan = (x >= head) & (x <= tail)
    a_fan = (2.0 * A0 - (G - 1.0) * x[fan] / tnow) / (G + 1.0)   # left-running fan from rest
    p[fan] = P0 * (a_fan / A0) ** (2.0 * G / (G - 1.0))
    ax.plot(x / 1e3, (p - P0) / 1e3, **EXACT)
    ax.set_xlim(-3.8, 4.4)
    ax.set_xlabel("distance [km]")
    ax.set_ylabel(r"$p - p_0$ [kPa]")
    ax.set_ylim(-12.8, 4.6)
    ax.text(3.75, (s["p1"] - P0) / 1e3 - 0.2, r"$p_1$", ha="center", va="center", fontsize=8)
    ax.text(0.2, (s["p2"] - P0) / 1e3 - 1.9, r"$p_2$", ha="center", fontsize=8)
    ax.annotate("shock on\nthe tail", xy=(xt / 1e3, -10.5), xytext=(2.6, -9.6), fontsize=7, ha="center",
                va="center", arrowprops=dict(arrowstyle="-", lw=0.4, color=GREY))
    ax.annotate("sonic flow\nalongside the body", xy=(xt / 1e3 + 0.10, -4.6), xytext=(-1.7, -7.6),
                fontsize=7, ha="center", va="center", arrowprops=dict(arrowstyle="-", lw=0.4, color=GREY))
    panel(ax, "c", x=-0.20, y=1.06)
    save(fig, "fig02_setup")


# ------------------------------------------------------------------ figure 4
def fig04_verification():
    """Shock tube profile and convergence on the smooth wave."""
    fig, axs = plt.subplots(1, 3, figsize=(W2, 2.35))
    case = cases.sod()
    makers = {"hllc": lambda n: FVSolver(case, n),
              "moc-cubic": lambda n: MoCSolver(case, n, interp="cubic"),
              "moc-cubiclim": lambda n: MoCSolver(case, n, interp="cubic-limited"),
              "moc-linear": lambda n: MoCSolver(case, n, interp="linear")}
    xe = np.linspace(0, 1, 2001)
    rho_ex, _, _ = riemann_exact((1.0, 0.0, 1.0), (0.125, 0.0, 0.1), case.gas.gamma,
                                 (xe - 0.5) / case.t_end)
    ax = axs[0]
    ax.plot(xe, rho_ex, label="exact", **EXACT)
    for sc in SCHEMES:
        out = run(makers[sc](200), dt_out=1.0)
        line(ax, out["x"], out["rho"], sc)
    ax.set_xlabel(r"$x$")
    ax.set_ylabel(r"density")
    ax.set_xlim(0.3, 0.95)
    ax.legend(loc="upper right", handlelength=2.6, fontsize=7)
    panel(ax, "a", x=0.03, y=0.12)

    names = {"hllc": "HLLC", "moc-cubic": "MoC cubic", "moc-cubiclim": "MoC limited cubic",
             "moc-linear": "MoC linear"}
    data = {}
    for tag in ("sod_wave", "sod", "wave"):
        f = ROOT / "data" / "checks" / f"check_exact_{tag}.json"
        if f.exists():
            for k, v in json.loads(f.read_text()).items():
                data.setdefault(k, v)
    for ax, key, letter, xl, yl in (
            (axs[1], "sod", "b", "cell size", r"$L_1$ error of the density"),
            (axs[2], "wave", "c", "cell size [m]", r"$L_1$ error of the pressure / amplitude")):
        for sc in SCHEMES:
            rows = data[key][names[sc]]
            h = np.array([r["h"] for r in rows])
            e = np.array([r["err"] for r in rows])
            ax.loglog(h, e, color=COLOR[sc], ls=STYLE[sc], marker=MARK[sc], ms=3.4, lw=1.0,
                      mfc="white" if sc != "hllc" else COLOR[sc], mew=0.9, label=LABEL[sc])
        ax.set_xlabel(xl)
        ax.set_ylabel(yl)
        panel(ax, letter)
    ax = axs[2]
    h = np.array([3.5, 9.0])
    for order, txt in ((1, "slope 1"), (2, "2"), (3, "3")):
        y = 2.5e-6 * (h / h[0]) ** order
        ax.plot(h, y, color=GREY, lw=0.5)
        ax.text(h[1] * 1.08, y[1], txt, fontsize=7, color=GREY, va="center")
    ax.set_ylim(1e-6, 1.5)
    ax.set_xticks([0.625, 2.5, 10])
    ax.set_xticklabels(["0.625", "2.5", "10"])
    ax.xaxis.set_minor_formatter(plt.NullFormatter())
    ax = axs[1]
    h = np.array([1 / 800, 1 / 250])
    ax.plot(h, 1.7e-3 * (h / h[0]), color=GREY, lw=0.5)
    ax.text(1 / 420, 3.7e-3, "slope 1", fontsize=7, color=GREY, va="bottom", ha="right")
    ax.set_xticks([1 / 800, 1 / 400, 1 / 200, 1 / 100])
    ax.set_xticklabels(["1/800", "1/400", "1/200", "1/100"])
    ax.xaxis.set_minor_formatter(plt.NullFormatter())
    fig.tight_layout(w_pad=1.0)
    save(fig, "fig04_verification")


# ------------------------------------------------------------------ figure 3
def fig03_regime_map():
    """Critical speed against blockage ratio, with the cases of the paper."""
    fig, ax = plt.subplots(figsize=(W1, 2.7))
    beta = np.linspace(0.0, 0.8, 401)
    vc = np.array([critical_mach(1.0 - b, G) if b > 0 else 1.0 for b in beta]) * A0 * 3.6
    ax.fill_between(beta, vc, 1300, color="#f0f0f0", lw=0)
    ax.plot(beta, vc, **EXACT)
    ax.text(0.57, 1080, "choked flow past the vehicle", ha="center", va="center", fontsize=8)
    ax.text(0.20, 470, "subsonic flow\npast the vehicle", ha="center", va="center", fontsize=8)
    b0 = A_V / A_T
    ax.plot([b0, b0], [200, 600], color=COLOR["hllc"], lw=2.2, solid_capstyle="butt")
    ax.plot([b0], [320], marker="o", ms=4.5, mfc="white", mec=INK, mew=0.8, ls="none")
    ax.plot([0.5], [720], marker="^", ms=4.8, mfc="white", mec=INK, mew=0.8, ls="none")
    lead = dict(arrowstyle="-", lw=0.4, color=GREY, shrinkA=1, shrinkB=3)
    ax.annotate("this study,\n200 to 600 km/h", xy=(b0, 545), xytext=(0.655, 560), fontsize=7,
                ha="center", va="center", arrowprops=lead)
    ax.annotate("benchmark of\nRudolf (1998)", xy=(b0, 320), xytext=(0.62, 110), fontsize=7,
                ha="center", va="center", arrowprops=lead)
    ax.annotate("base case of\nVardy (2023)", xy=(0.5, 720), xytext=(0.66, 800), fontsize=7,
                ha="center", va="center", arrowprops=lead)
    ax.set_xlim(0, 0.8)
    ax.set_ylim(0, 1250)
    ax.set_xlabel(r"blockage ratio $\beta = A_v / A_t$")
    ax.set_ylabel("vehicle speed [km/h]")
    k = int(np.argmin(np.abs(beta - 0.30)))
    ax.annotate(r"critical speed $V_{\rm cr}(\beta)$", xy=(beta[k], vc[k]), xytext=(0.36, 930),
                fontsize=7.5, ha="left", va="center", arrowprops=lead)
    save(fig, "fig03_regime_map")



# ------------------------------------------------------------------ long tube: helpers
TUBE_SPEEDS = [200, 260, 320, 350, 380, 395, 405, 420, 440, 460, 500, 550, 600]
Q_DYN = lambda v: 0.5 * RHO0 * (v / 3.6) ** 2 * A_V      # reference force for the drag


def tube_rows(dx, fric=False, opt=""):
    """Metrics of all tube runs at one cell size: {scheme: [(speed, metrics), ...]}."""
    out = {}
    for sc in SCHEMES:
        rows = []
        for v in TUBE_SPEEDS:
            d = load(tube_tag(v, sc, dx, fric, opt))
            if d is not None:
                rows.append((v, tube_metrics(d)))
        out[sc] = rows
    return out


def finest_tube_dx(speeds=(320, 395, 600), choices=(0.5, 1, 2, 4)):
    for dx in choices:
        if all(load(tube_tag(v, sc, dx)) is not None for v in speeds for sc in SCHEMES):
            return dx
    return None


def mark_breakdown(ax, v, sc, y):
    ax.plot([v], [y], marker="x", ms=5, mew=1.2, color=COLOR[sc], ls="none", clip_on=False)


# ------------------------------------------------------------------ figure 6
def fig06_tube_speed(dx=None):
    """Long tube: late-time state against vehicle speed, schemes against exact."""
    dx = dx or 2                                   # the baseline grid of the paper
    rows = tube_rows(dx)
    vv = np.linspace(190, 610, 421)
    ex = [exact_tube(v) for v in vv]
    fig, axs = plt.subplots(2, 2, figsize=(W2, 4.7), sharex=True)
    spec = [("p_body", lambda e: (e["p_body"] - P0) / 1e3, 1e-3, r"pressure alongside the body, $p_b - p_0$ [kPa]"),
            ("p_ahead", lambda e: (e["p1"] - P0) / 1e3, 1e-3, r"pressure ahead of the nose, $p_1 - p_0$ [kPa]"),
            ("p_behind", lambda e: (e["p2"] - P0) / 1e3, 1e-3, r"pressure behind the tail, $p_2 - p_0$ [kPa]"),
            ("drag", lambda e: e["drag"] / 1e3, 1e-3, r"drag of the vehicle, $D$ [kN]")]
    for ax, (key, fex, scale, lab), letter in zip(axs.flat, spec, "abcd"):
        ax.plot(vv, [fex(e) for e in ex], label="exact", **EXACT)
        ax.axvline(V_CRIT_KMH, color=GREY, lw=0.5, ls=(0, (2, 2)))
        for sc in SCHEMES:
            ok = [(v, m) for v, m in rows[sc] if m["failed_at"] is None]
            bad = [v for v, m in rows[sc] if m["failed_at"] is not None]
            y = [m[key] * scale for _, m in ok]
            ax.plot([v for v, _ in ok], y, color=COLOR[sc], marker=MARK[sc], ms=3.6, lw=0.7,
                    ls=STYLE[sc], mfc="white" if sc != "hllc" else COLOR[sc], mew=0.9,
                    label=LABEL[sc], zorder=ZO[sc])
            for v in bad:
                ax.plot([v], [0.03], marker="x", ms=5, mew=1.2, color=COLOR[sc], ls="none",
                        transform=ax.get_xaxis_transform(), clip_on=False, zorder=5)
        ax.set_ylabel(lab)
        panel(ax, letter, x=0.03 if letter in "bd" else 0.90, y=0.97)
    axs[0, 0].text(V_CRIT_KMH + 5, 0.96, r"$V_{\rm cr}$", fontsize=7.5, color=GREY, va="top",
                   transform=axs[0, 0].get_xaxis_transform())
    axs[0, 1].legend(loc="upper left", bbox_to_anchor=(0.0, 0.90), handlelength=2.8)
    for ax in axs[1]:
        ax.set_xlabel("vehicle speed [km/h]")
    if any(m["failed_at"] is not None for sc in SCHEMES for _, m in rows[sc]):
        axs[1, 1].text(0.03, 0.62, r"$\times$ on the axis: the run broke down",
                       transform=axs[1, 1].transAxes, ha="left", fontsize=7, color=GREY)
    fig.tight_layout(h_pad=0.6, w_pad=1.2)
    save(fig, "fig06_tube_speed")
    return dx


# ------------------------------------------------------------------ figure 7
def fig07_tube_profiles(dx=None, speeds=(395, 600)):
    """Long tube: profiles along the vehicle at the end of the run."""
    dx = dx or 2
    fig, axs = plt.subplots(3, 2, figsize=(W2, 5.6), sharex=True)
    for col, v in enumerate(speeds):
        sp = v / 3.6
        xi = np.linspace(-60, 260, 1601)
        rho_x, u_x, p_x, M_x = exact_profile(v, xi)
        ex = exact_tube(v)
        case = cases.tube(speed_kmh=v)
        axs[0, col].plot(xi, (p_x - P0) / 1e3, label="exact", **EXACT)
        axs[1, col].plot(xi, M_x, **EXACT)
        axs[2, col].axhline(1.0, **EXACT)
        for sc in SCHEMES:
            d = load(tube_tag(v, sc, dx))
            if d is None:
                continue
            if d["meta"]["failed_at"] is not None:
                axs[0, col].plot([], [], color=COLOR[sc], ls=STYLE[sc],
                                 label=LABEL[sc] + ": broke down")
                continue
            w = d["win_xi"]
            r, u, pp = (d["win_rho"][-1].astype(float), d["win_u"][-1].astype(float),
                        d["win_p"][-1].astype(float))
            A = A_T - case.vehicle.area_at(w)
            line(axs[0, col], w, (pp - P0) / 1e3, sc)
            line(axs[1, col], w, (sp - u) / np.sqrt(G * pp / r), sc)
            line(axs[2, col], w, r * (sp - u) * A / ex["mass_flow"], sc)
        for row in range(3):
            ax = axs[row, col]
            ax.axvspan(0, RAMP, color="#f0f0f0", lw=0)
            ax.axvspan(L_V - RAMP, L_V, color="#f0f0f0", lw=0)
            ax.set_xlim(-60, 260)
        reg = "subcritical" if ex["regime"] == "subcritical" else "choked"
        axs[0, col].set_title(f"{v} km/h ({reg})", fontsize=8.5)
        axs[2, col].set_xlabel(r"distance from the tail tip, $\xi$ [m]")
    axs[0, 0].set_ylabel(r"$p - p_0$ [kPa]")
    axs[1, 0].set_ylabel("Mach number relative\nto the vehicle")
    axs[2, 0].set_ylabel("mass flow relative to the\nvehicle / exact value")
    axs[0, 0].legend(loc="center", handlelength=2.8, fontsize=7)
    axs[0, 0].set_ylim(-6.6, 0.4)                 # room for the words tail and nose below the curves
    for ax, letter in zip(axs.flat, "abcdef"):
        panel(ax, letter, x=0.905, y=0.60)
    axs[0, 0].text(RAMP / 2, 0.04, "tail", transform=axs[0, 0].get_xaxis_transform(), ha="center",
                   fontsize=7, color=GREY)
    axs[0, 0].text(L_V - RAMP / 2, 0.04, "nose", transform=axs[0, 0].get_xaxis_transform(),
                   ha="center", fontsize=7, color=GREY)
    fig.tight_layout(h_pad=0.5, w_pad=1.2)
    save(fig, "fig07_tube_profiles")
    return dx


# ------------------------------------------------------------------ figure 8
def fig08_wake(v=460, dx=2):
    """Choked flow in the run from rest: where the tail shock goes.  Pressure along the
    tunnel at the end of the run, rear end of the supersonic zone and drag against the
    time since the vehicle reached its speed."""
    sp = v / 3.6
    ex = exact_tube(v)
    fig = plt.figure(figsize=(W2, 4.3))
    gs = fig.add_gridspec(2, 2, height_ratios=[0.85, 1.0])
    ax0, ax1, ax2 = fig.add_subplot(gs[0, :]), fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])
    xi = np.linspace(-3400, 400, 3801)
    _, _, p_x, _ = exact_profile(v, xi)
    ax0.plot(xi, (p_x - P0) / 1e3, label="exact", **EXACT)
    ax1.axhline(0.0, color=GREY, lw=0.5)
    ax2.axhline(ex["drag"] / 1e3, label="exact", **EXACT)
    for sc in SCHEMES:
        d = load(tube_tag(v, sc, dx) + "_wide")
        if d is None:
            continue
        t0 = d["meta"]["t_cruise"][0]
        w, tw = d["win_xi"], d["win_t"]
        line(ax0, w, (d["win_p"][-1].astype(float) - P0) / 1e3, sc)
        spw = np.interp(tw, d["t"], d["speed"])[:, None]
        M = (spw - d["win_u"]) / np.sqrt(G * d["win_p"].astype(float) / d["win_rho"])
        rear = np.array([w[m > 1.0].min() if (m > 1.0).any() else np.nan for m in M])
        line(ax1, tw - t0, rear, sc)
        t = d["t"]
        k = t > t0 + 0.3
        drag = np.gradient(d["work"], t)[k] / sp
        line(ax2, t[k] - t0, drag / 1e3, sc)
    ax0.axvspan(0, L_V, color="#e4e4e4", lw=0, zorder=0)
    ax0.text(L_V / 2, 0.06, "vehicle", transform=ax0.get_xaxis_transform(), ha="center", fontsize=7,
             color=GREY, rotation=90, va="bottom")
    ax0.set_xlim(-3400, 400)
    ax0.set_xlabel(r"distance from the tail tip, $\xi$ [m]")
    ax0.set_ylabel(r"$p - p_0$ [kPa]")
    ax0.legend(loc="center", bbox_to_anchor=(0.55, 0.45), handlelength=2.8, fontsize=7, ncol=1)
    for ax in (ax1, ax2):
        ax.set_xlim(0, 20)
        ax.set_xlabel("time since the vehicle reached its speed [s]")
    ax1.set_ylabel("rear end of the supersonic zone,\n" + r"$\xi$ [m]")
    ax2.set_ylabel(r"drag of the vehicle, $D$ [kN]")
    ax2.set_ylim(0, 125)
    for ax, letter, x, y in ((ax0, "a", 0.02, 0.14), (ax1, "b", 0.03, 0.14), (ax2, "c", 0.90, 0.60)):
        panel(ax, letter, x=x, y=y)
    fig.tight_layout(h_pad=0.7, w_pad=1.2)
    save(fig, "fig08_wake")


# ------------------------------------------------------------------ figure 9
def fig09_tube_errors(dx=None, v_sub=395, v_choked=600):
    """Long tube: (a) error of the pressure alongside the body against the Mach
    number there, subcritical speeds, with what the two sensitivity relations give for the
    scheme's own errors of mass flow and total pressure; (b) the same error
    against cell size at one subcritical speed; (c) error of the drag against
    cell size, choked.  Pressure errors are a share of the exact suction."""
    dx = dx or 2
    fig, axs = plt.subplots(1, 3, figsize=(W2, 2.6))
    kw = lambda sc: dict(color=COLOR[sc], marker=MARK[sc], ms=3.6, lw=0.9, ls=STYLE[sc],
                         mfc="white" if sc != "hllc" else COLOR[sc], mew=0.9, label=LABEL[sc])

    def late(d, key, seconds=4.0):
        t = d["t"]
        return float(np.mean(d[key][t >= t[-1] - seconds]))

    def predicted(d, ex, v):
        """The two sensitivity relations with the errors of mass flow and of total pressure
        (vehicle frame) that the run itself has at mid-body."""
        sp = v / 3.6
        p, r, u = late(d, "Vm_p"), late(d, "Vm_rho"), late(d, "Vm_u")
        M = (sp - u) / np.sqrt(G * p / r)
        pt = p * (1 + 0.5 * (G - 1) * M * M) ** (G / (G - 1))
        Mb, pb = ex["M_body"], ex["p_body"]
        pt_ex = pb * (1 + 0.5 * (G - 1) * Mb * Mb) ** (G / (G - 1))
        em = (-late(d, "Vm_mdot_rel") - ex["mass_flow"]) / ex["mass_flow"]
        et = (pt_ex - pt) / pt_ex
        return (-G * Mb ** 2 * em - (1 + (G - 1) * Mb ** 2) * et) / (1 - Mb ** 2) * pb

    ax = axs[0]
    sub = [v for v in TUBE_SPEEDS if v < V_CRIT_KMH]
    for sc in SCHEMES:
        Mb, err, pre = [], [], []
        for v in sub:
            d, ex = load(tube_tag(v, sc, dx)), exact_tube(v)
            if d is None or d["meta"]["failed_at"] is not None:
                continue
            m = tube_metrics(d)
            if m["mach_max"] > 1.0:
                continue                                  # the scheme has left the subsonic solution
            suction = P0 - ex["p_body"]
            Mb.append(ex["M_body"])
            err.append(abs(m["p_body"] - (ex["p_body"] - P0)) / suction)
            pre.append(abs(predicted(d, ex, v)) / suction)
        ax.semilogy(Mb, err, **kw(sc))
        ax.semilogy(Mb, pre, ls="none", marker="+", ms=6.5, mew=1.0, color=COLOR[sc], zorder=4)
    ax.set_xlabel(r"exact Mach number alongside the body, $M_b$")
    ax.set_ylabel(r"error of the body pressure / suction")
    hs, ls = ax.get_legend_handles_labels()
    hs.append(Line2D([], [], ls="none", marker="+", ms=6.5, mew=1.0, color=GREY))
    ls.append("linear estimate")
    fig.legend(hs, ls, loc="upper center", ncol=5, fontsize=7, handlelength=2.6, columnspacing=1.3)
    dxs = [4, 2, 1, 0.5]
    for ax, v, key, lab in ((axs[1], v_sub, "p_body", f"the same error at {v_sub} km/h"),
                            (axs[2], v_choked, "drag", r"error of the drag, $|\delta D|/D$, at " + f"{v_choked} km/h")):
        ex = exact_tube(v)
        ref, scale = (ex["p_body"] - P0, P0 - ex["p_body"]) if key == "p_body" else (ex["drag"], ex["drag"])
        for sc in SCHEMES:
            h, e = [], []
            for c in dxs:
                d = load(tube_tag(v, sc, c))
                if d is None:
                    continue
                if d["meta"]["failed_at"] is not None:
                    ax.plot([c], [0.92], marker="x", ms=5, mew=1.2, color=COLOR[sc], ls="none",
                            transform=ax.get_xaxis_transform(), zorder=5)
                    ax.annotate("broke down", xy=(c, 0.92), xycoords=ax.get_xaxis_transform(),
                                xytext=(-5, 0), textcoords="offset points", ha="right", va="center",
                                fontsize=7, color=GREY)
                    continue
                m = tube_metrics(d)
                if v < V_CRIT_KMH and m["mach_max"] > 1.0:
                    continue                              # has left the subsonic solution
                h.append(c)
                e.append(abs(m[key] - ref) / scale)
            if h:
                ax.loglog(h, e, **kw(sc))
        ax.set_xlabel("cell size [m]")
        ax.set_ylabel(lab)
        ax.set_xticks(dxs)
        ax.set_xticklabels([f"{c:g}" for c in dxs])
        ax.xaxis.set_minor_formatter(plt.NullFormatter())
        has_half = any(load(tube_tag(v, sc, 0.5)) is not None for sc in SCHEMES)
        ax.set_xlim(0.42 if has_half else 0.84, 4.8)
    axs[2].set_ylim(top=6.0)                              # room for the panel letter above the data
    for ax, letter in zip(axs, "abc"):
        panel(ax, letter)
    fig.tight_layout(w_pad=0.9, rect=(0, 0, 1, 0.93))
    save(fig, "fig09_tube_errors")
    return dx


# ------------------------------------------------------------------ figure 10
def frame_runs(v):
    """The runs of frame_test.py at one speed (started from the exact state or from uniform flow)."""
    f = TABLES / f"frame_test_vehicle_{v:g}.json"
    return json.loads(f.read_text())["vehicle"] if f.exists() else []


def fig10_frames(v=460, speeds=(420, 460, 600)):
    """Each scheme started from the exact choked solution: (a) grid fixed in the tunnel,
    where the jump of the characteristics schemes leaves the tail; (b) grid moving with
    the vehicle, pressure along the tail; (c) drag against the exact drag on both grids."""
    rows = frame_runs(v)
    prof = TABLES / f"frame_test_profile_{v:g}.json"
    if not rows or not prof.exists():
        print("fig10: no frame-test runs; run frame_test.py first")
        return
    pick = lambda rr, frame, sc: next((r for r in rr if r["frame"] == frame and r["scheme"] == sc
                                       and r["start"] == "exact" and r["dx"] == 2.0 and r["n_iter"] == 3), None)
    fig, axs = plt.subplots(1, 3, figsize=(W2, 2.75), gridspec_kw=dict(width_ratios=[1.0, 1.15, 1.0]))

    ax = axs[0]
    sp = v / 3.6
    for sc in SCHEMES:
        r = pick(rows, "tunnel", sc)
        if r is None:
            continue
        t = np.array([h["t"] for h in r["hist"]])
        x = np.array([h["xi_rear"] for h in r["hist"]])
        k = t <= 3.0
        line(ax, t[k], x[k], sc)
    tt = np.array([1.35, 2.75])
    ax.plot(tt, -60.0 - sp * (tt - 1.35), color=GREY, lw=0.6)
    ax.text(1.95, -105, r"slope $-V$", fontsize=7, color=GREY, ha="left", va="bottom")
    ax.set_xlim(0, 3)
    ax.set_xlabel("time after the start [s]")
    ax.set_ylabel("rear end of the supersonic zone,\n" + r"$\xi$ [m]")

    ax = axs[1]
    xi = np.linspace(-30, 60, 1801)
    _, _, p_x, _ = exact_profile(v, xi)
    ax.plot(xi, (p_x - P0) / 1e3, label="exact", **EXACT)
    for r in json.loads(prof.read_text())["vehicle"]:
        pr = r["profile"]
        x = np.array(pr["xi"])
        sel = (x >= -30) & (x <= 60)
        pp = np.array(pr["p"])[sel]
        pp = pp - P0 if pp.mean() > 0.5 * P0 else pp          # stored absolute
        line(ax, x[sel], pp / 1e3, r["scheme"])
    ax.axvspan(0, RAMP, color="#e4e4e4", lw=0, zorder=0)
    ax.text(RAMP / 4, 0.45, "tail", transform=ax.get_xaxis_transform(), ha="center", va="center", fontsize=7,
            color=GREY, rotation=90)
    ax.set_xlim(-30, 60)
    ax.set_xlabel(r"distance from the tail tip, $\xi$ [m]")
    ax.set_ylabel(r"$p - p_0$ [kPa]")

    ax = axs[2]
    off = {"hllc": -0.27, "moc-cubic": -0.09, "moc-cubiclim": 0.09, "moc-linear": 0.27}
    for i, vv in enumerate(speeds):
        rr, ex = frame_runs(vv), exact_tube(vv)
        for sc in SCHEMES:
            for frame, filled in (("tunnel", False), ("vehicle", True)):
                r = pick(rr, frame, sc)
                if r is None:
                    continue
                if r["failed_at"] is not None:
                    ax.plot([i + off[sc]], [0.06], marker="x", ms=5, mew=1.2, color=COLOR[sc], ls="none",
                            transform=ax.get_xaxis_transform(), clip_on=False, zorder=5)
                    continue
                dm = np.mean([h["drag"] for h in r["hist"] if 5.0 - 1e-9 <= h["t"] <= 9.0 + 1e-9])
                ax.plot([i + off[sc]], [dm / ex["drag"]], marker=MARK[sc], ms=4.4, mew=0.9, ls="none",
                        color=COLOR[sc], mfc=COLOR[sc] if filled else "white", zorder=4)
    ax.axhline(1.0, **{**EXACT, "zorder": 1})
    ax.set_yscale("log")
    ax.set_ylim(0.15, 60)
    ax.set_yticks([0.2, 0.5, 1, 2, 5, 10, 20])
    ax.set_yticklabels(["0.2", "0.5", "1", "2", "5", "10", "20"])
    ax.yaxis.set_minor_formatter(plt.NullFormatter())
    ax.set_xticks(range(len(speeds)))
    ax.set_xticklabels([f"{vv}" for vv in speeds])
    ax.set_xlim(-0.5, len(speeds) - 0.5)
    ax.grid(axis="x", visible=False)
    ax.set_xlabel("vehicle speed [km/h]")
    ax.set_ylabel("drag / exact drag")
    key = [Line2D([], [], ls="none", marker="o", ms=4.4, mew=0.9, color=GREY, mfc="white"),
           Line2D([], [], ls="none", marker="o", ms=4.4, mew=0.9, color=GREY, mfc=GREY)]
    ax.legend(key, ["grid fixed in the tunnel", "grid moving with the vehicle"], loc="upper right",
              fontsize=7, handletextpad=0.2, borderpad=0.1, borderaxespad=0.3, labelspacing=0.3)

    hs, ls = axs[1].get_legend_handles_labels()
    fig.legend(hs, ls, loc="upper center", ncol=5, fontsize=7, handlelength=2.6, columnspacing=1.3)
    for ax, letter, x, y in ((axs[0], "a", 0.04, 0.14), (axs[1], "b", 0.86, 0.14), (axs[2], "c", 0.86, 0.66)):
        panel(ax, letter, x=x, y=y)
    fig.tight_layout(w_pad=0.9, rect=(0, 0, 1, 0.93))
    save(fig, "fig10_frames")


# ------------------------------------------------------------------ closed tunnel: helpers
def closed_tag(case, sc, dx, v=None):
    return f"{case}" + (f"_v{v:g}" if v else "") + f"_{sc}_dx{dx:g}"


def closed(case, sc, dx, v=None):
    return load(closed_tag(case, sc, dx, v))


def speed_series(fric=True):
    """(label speed, case name, speed option) of the closed-tunnel series."""
    c3, c1 = ("thermo3", "fast3") if fric else ("thermo1", "fast1")
    return [(320, c3, None)] + [(v, c1 if not fric else "fast3", v) for v in (350, 380, 420, 500, 600)]


SEQ = ["#9ec5f4", "#6ba6ee", "#3d86e0", "#2067c0", "#124a94", "#0a2f66"]     # one hue, light to dark


# ------------------------------------------------------------------ figure 5
def fig05_benchmark(dx=None):
    """Rudolf's THERMO-3 case at 320 km/h: pressures, mass, relative mass flow."""
    dx = dx or 2                                   # the baseline grid of the paper
    fig, axs = plt.subplots(2, 2, figsize=(W2, 4.6))
    runs = {sc: closed("thermo3", sc, dx) or closed("thermo3", sc, 2) for sc in SCHEMES}
    for sc in SCHEMES:
        d = runs[sc]
        if d is None:
            continue
        line(axs[0, 0], d["t"], (d["T1_p"] - P0) / 1e3, sc)
        line(axs[0, 1], d["t"], (d["T5_p"] - P0) / 1e3, sc)
        dm = np.maximum.accumulate(np.abs(d["mass"] - d["mass"][0]) / d["mass"][0])
        axs[1, 0].semilogy(d["t"][1:], np.maximum(dm[1:], 1e-17), color=COLOR[sc], ls=STYLE[sc],
                           lw=LW[sc], zorder=ZO[sc], label=LABEL[sc])
    axs[0, 0].set_ylabel(r"$p - p_0$ at the rear end, T1 [kPa]")
    axs[0, 1].set_ylabel(r"$p - p_0$ at the front end, T5 [kPa]")
    axs[1, 0].set_ylabel("largest change of the total\nair mass up to the time $t$")
    axs[1, 0].set_ylim(1e-17, 1e-1)
    axs[0, 0].legend(loc="lower right", handlelength=2.8, fontsize=7)
    ax = axs[1, 1]
    for sc in SCHEMES:
        d = runs[sc]
        if d is None:
            continue
        md = np.array([-d[n + "_mdot_rel"] for n in ("V1", "V2", "V3", "V4")])
        k = (d["t"] > 20.0) & (d["t"] < 150.0)
        spread = 100 * (md.max(axis=0) - md.min(axis=0)) / np.maximum(md.mean(axis=0), 1e-9)
        spread = np.convolve(spread, np.ones(21) / 21, mode="same")       # 2 s running mean
        line(ax, d["t"][k], spread[k], sc)
    ax.set_ylabel("spread of the relative mass flow\namong V1 to V4 [% of their mean]")
    ax.set_ylim(0, None)
    for ax, letter in zip(axs.flat, "abcd"):
        ax.set_xlabel("time [s]")
        ax.set_xlim(0, 200)
        panel(ax, letter)
    fig.tight_layout(h_pad=0.6, w_pad=1.2)
    save(fig, "fig05_benchmark")
    return dx


# ------------------------------------------------------------------ figure 11
def fig11_closed_onset(dx=2, fric=True):
    """Closed tunnel: largest Mach number alongside the vehicle (FV) and the
    mass change of the three MoC variants, for a series of top speeds.  The top
    speeds are a grey ramp, light to dark, because the four scheme colours are
    kept for the schemes."""
    fig, axs = plt.subplots(2, 2, figsize=(W2, 4.6))
    axs = axs.ravel()
    series = speed_series(fric)
    order = (("moc-cubic", "MoC, cubic"), ("moc-cubiclim", "MoC, limited cubic"), ("moc-linear", "MoC, linear"))
    for (v, case, opt), col in zip(series, GREYS):
        d = closed(case, "hllc", dx, opt)
        if d is not None and "mach_rel_max" in d:
            axs[0].plot(d["t"], d["mach_rel_max"], color=col, lw=1.1, label=f"{v}")
        for ax, (sc, _) in zip(axs[1:], order):
            m = closed(case, sc, dx, opt)
            if m is None:
                continue
            dm = np.abs(m["mass"] - m["mass"][0]) / m["mass"][0]
            ok = np.isfinite(dm)
            ax.semilogy(m["t"][ok][1:], np.maximum(dm[ok][1:], 1e-9), color=col, lw=1.1, label=f"{v}")
            if m["meta"]["failed_at"] is not None:
                ax.plot([m["t"][ok][-1]], [max(dm[ok][-1], 1e-9)], marker="x", ms=5, mew=1.2, color=col,
                        zorder=5)
    axs[0].axhline(1.0, color=GREY, lw=0.5, ls=(0, (2, 2)))
    axs[0].set_ylabel("largest Mach number alongside\nthe vehicle (finite volume)")
    for ax, (_, name) in zip(axs[1:], order):
        ax.set_ylabel("change of the total air mass\n(" + name + ")")
        ax.set_ylim(1e-7, 2)
        ax.set_yticks([1e-6, 1e-4, 1e-2, 1])
    for ax, letter in zip(axs, "abcd"):
        ax.set_xlabel("time [s]")
        ax.set_xlim(0, 200)
        panel(ax, letter, x=0.90, y=0.14 if letter != "a" else 0.96)
    hs, ls = axs[0].get_legend_handles_labels()
    fig.legend(hs, [f"{l} km/h" for l in ls], title="top speed", ncol=6, fontsize=7, title_fontsize=7,
               loc="upper center", handlelength=1.6, columnspacing=1.2)
    fig.tight_layout(h_pad=0.6, w_pad=1.0, rect=(0, 0, 1, 0.92))
    save(fig, "fig11_closed_onset" + ("" if fric else "_nofric"))


# ------------------------------------------------------------------ figure 12
def fig12_closed_case(v=380, dx=2, fric=True):
    """Closed tunnel at one top speed: pressure at the two ends, total mass,
    largest Mach number alongside the vehicle; all four schemes."""
    case = "fast3" if fric else "fast1"
    fig, axs = plt.subplots(2, 2, figsize=(W2, 4.6))
    t_stop = None
    for sc in SCHEMES:
        d = closed(case, sc, dx, v)
        if d is None:
            continue
        t = d["t"]
        ok = np.isfinite(d["mass"])
        for ax, n in ((axs[0, 0], "T1"), (axs[0, 1], "T5")):
            ax.plot(t[ok], (d[n + "_p"][ok] - P0) / 1e3, color=COLOR[sc], ls=STYLE[sc], lw=LW[sc],
                    zorder=ZO[sc], label=LABEL[sc] if n == "T1" else None)
        dm = (d["mass"] - d["mass"][0]) / d["mass"][0]
        axs[1, 0].plot(t[ok], 100 * dm[ok], color=COLOR[sc], ls=STYLE[sc], lw=LW[sc], zorder=ZO[sc])
        axs[1, 1].plot(t[ok], d["mach_rel_max"][ok], color=COLOR[sc], ls=STYLE[sc], lw=LW[sc], zorder=ZO[sc])
        if d["meta"]["failed_at"] is not None:
            for ax, y in ((axs[0, 0], (d["T1_p"][ok][-1] - P0) / 1e3), (axs[0, 1], (d["T5_p"][ok][-1] - P0) / 1e3),
                          (axs[1, 0], 100 * dm[ok][-1]), (axs[1, 1], d["mach_rel_max"][ok][-1])):
                ax.plot([t[ok][-1]], [y], marker="x", ms=5, mew=1.2, color=COLOR[sc])
        if sc == "hllc":
            moving = t[d["speed"] > 0.0]
            t_stop = float(moving[-1]) if moving.size else None
            tc = d["meta"]["t_cruise"]
    axs[1, 1].axhline(1.0, color=GREY, lw=0.5, ls=(0, (2, 2)))
    for ax in axs.flat:
        if t_stop:
            ax.axvspan(tc[0], tc[1], color="#efefef", lw=0, zorder=0)
            ax.axvline(t_stop, color=GREY, lw=0.5, ls=":")
    axs[0, 0].set_ylabel(r"$p - p_0$ at the rear end, T1 [kPa]")
    axs[0, 1].set_ylabel(r"$p - p_0$ at the front end, T5 [kPa]")
    axs[1, 0].set_ylabel("change of the total air mass [%]")
    axs[1, 1].set_ylabel("largest Mach number alongside\nthe vehicle")
    axs[0, 0].legend(loc="upper left", handlelength=2.8, fontsize=7)
    for ax, letter, x, y in zip(axs.flat, "abcd", (0.90, 0.04, 0.04, 0.04), (0.96, 0.14, 0.14, 0.96)):
        ax.set_xlabel("time [s]")
        panel(ax, letter, x=x, y=y)
    fig.tight_layout(h_pad=0.6, w_pad=1.2)
    save(fig, f"fig12_closed_{v}" + ("" if fric else "_nofric"))


FIGURES = {}


def register():
    for k, v in list(globals().items()):
        if k.startswith("fig") and callable(v) and k[3:5].isdigit():
            FIGURES[int(k[3:5])] = v


if __name__ == "__main__":
    register()
    todo = [int(a) for a in sys.argv[1:]] or sorted(FIGURES)
    for n in todo:
        FIGURES[n]()
