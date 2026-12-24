"""Figure: onset of choking against the friction parameter (from onset_friction.py).

    python fig_onset_friction.py      writes ../figures/figC1_onset_friction.pdf / .png
"""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import make_figures as MF          # same lettering and style as the other figures
from paperlib import GREY, INK, TABLES, V_CRIT_KMH

BLUE, BLUE_FILL = "#1f5fa8", "#cfe0f5"


def main():
    d = json.loads((TABLES / "onset_friction.json").read_text())
    rows = d["onset"]
    fac = sorted((r for r in rows if r["route"] == "factor"), key=lambda r: r["phi"])
    lng = sorted((r for r in rows if r["route"] == "length"), key=lambda r: r["phi"])
    phi_case = next(r["phi"] for r in fac if r["Cf_scale"] == 1.0)

    x = np.array([r["phi"] for r in fac])
    hi = np.array([r["onset_early_kmh"] for r in fac])
    lo = np.array([r["onset_late_kmh"] for r in fac])

    fig, ax = plt.subplots(figsize=(MF.W2 * 0.75, 3.6))
    ax.fill_between(x, lo, hi, color=BLUE_FILL, lw=0, zorder=1)
    ax.plot(x, hi, color=BLUE, lw=1.4, zorder=3, label="air pushed ahead (early)")
    ax.plot(x, lo, color=BLUE, lw=1.4, ls=(0, (4, 1.5)), zorder=3, label="air ahead at rest (late)")
    ax.plot([r["phi"] for r in lng], [r["onset_early_kmh"] for r in lng], "o", ms=3.6, mfc="white",
            mec=INK, mew=0.8, zorder=4, label="vehicle length changed")
    ax.plot([r["phi"] for r in lng], [r["onset_late_kmh"] for r in lng], "o", ms=3.6, mfc="white",
            mec=INK, mew=0.8, zorder=4)
    ax.axhline(V_CRIT_KMH, color=GREY, lw=0.6, ls=(0, (2, 2)), zorder=2)
    ax.text(9.9, V_CRIT_KMH + 6, "critical speed without friction", ha="right", va="bottom",
            fontsize=7, color=GREY)

    # finite-volume runs of the paper at the case value: filled = choked in the run
    runs = ((-0.09, "s", ((320, False), (350, False), (380, True))),          # closed tunnel
            (+0.09, "^", ((380, False), (420, False), (460, False), (600, True))))   # long tunnel, 20 s
    for dx_, mk, pts in runs:
        for v, ch in pts:
            ax.plot(phi_case + dx_, v, mk, ms=4.2, mec=INK, mew=0.8, mfc=INK if ch else "white", zorder=5)
    ax.plot([], [], "s", ms=4.2, mec=INK, mfc=INK, label="closed tunnel run: choked / not")
    ax.plot([], [], "^", ms=4.2, mec=INK, mfc="white", label="long tunnel run, after 20 s: choked / not")
    kw = dict(fontsize=7, color=INK, ha="center", va="center")
    ax.text(6.9, 640, "chokes at once", **kw)
    ax.text(6.9, 325, "chokes after a time at speed\n(tunnel and time decide)", **kw)
    ax.text(6.9, 175, "stays subsonic", **kw)

    ax.set_xlabel(r"friction parameter $\Phi = (C_{f,t}P_t + C_{f,v}P_v)\,L_v/(A_t - A_v)$")
    ax.set_ylabel("vehicle speed at the onset of choking [km/h]")
    ax.set_xlim(0, 10)
    ax.set_ylim(150, 680)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, fontsize=6.6, handlelength=2.0,
              columnspacing=1.2)

    top = ax.secondary_xaxis("top", functions=(lambda p: p / phi_case * 200.0,
                                               lambda L: L / 200.0 * phi_case))
    top.set_xlabel("vehicle length with the friction factors of the case [m]", fontsize=7.5)
    top.tick_params(labelsize=7, direction="in")
    fig.tight_layout()
    MF.save(fig, "figC1_onset_friction")


if __name__ == "__main__":
    main()
