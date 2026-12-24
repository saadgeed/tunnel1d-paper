"""Tables of paper P01, written as LaTeX into ../tables/.

    python make_tables.py

Every number comes from the run files in ../data/runs/ and from the exact
solutions in tunnel1d/exact.py.  A value that has no run behind it is "--".
"""
import json
from pathlib import Path

import numpy as np

from paperlib import SCHEMES, P0, load, exact_tube, tube_metrics

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "tables"
OUT.mkdir(parents=True, exist_ok=True)
HEAD = {"hllc": "FV (HLLC)", "moc-cubic": "MoC, cubic", "moc-cubiclim": "MoC, limited cubic",
        "moc-linear": "MoC, linear"}
NA = "--"


def sci(x, digits=1):
    """1.2e-05 -> $1.2\\times10^{-5}$"""
    if x is None or not np.isfinite(x):
        return NA
    if x == 0:
        return "0"
    e = int(np.floor(np.log10(abs(x))))
    m = x / 10 ** e
    if round(abs(m), digits) >= 10:
        m, e = m / 10, e + 1
    return f"${m:.{digits}f}\\times10^{{{e}}}$"


def num(x, fmt="{:.0f}"):
    if x is None or not np.isfinite(x):
        return NA
    s = fmt.format(x)
    if float(s) == 0:
        s = s.replace("-", "")
    return s.replace("-", "$-$")


DRIFT_LIMIT = 10.0      # Pa between the two halves of the averaging window


def dagger(m, key):
    """Mark of a pressure that has not settled at the end of the run."""
    dr = m.get(key + "_drift")
    return r"$^{\dagger}$" if dr is not None and np.isfinite(dr) and abs(dr) > DRIFT_LIMIT else ""


def write(name, lines):
    (OUT / f"{name}.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("wrote", name)


def tube_tag(v, sc, dx, extra=""):
    return f"tube_v{v:g}{extra}_{sc}_dx{dx:g}"


# ------------------------------------------------------------------ verification
def tab_verif():
    f = ROOT / "data" / "checks" / "check_exact_sod_wave.json"
    d = json.loads(f.read_text())
    names = {"hllc": "HLLC", "moc-cubic": "MoC cubic", "moc-cubiclim": "MoC limited cubic",
             "moc-linear": "MoC linear"}
    L = [r"\begin{tabular}{lcccccc}", r"\toprule",
         r" & \multicolumn{3}{c}{Shock tube, 800 cells} & \multicolumn{3}{c}{Smooth wave, cell size 0.625 m} \\",
         r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
         r"Scheme & $L_1$ error & order & mass change & $L_1$ error & order & mass change \\", r"\midrule"]
    for sc in SCHEMES:
        s, w = d["sod"][names[sc]][-1], d["wave"][names[sc]][-1]
        ms = "round-off" if abs(s["mass"]) < 1e-13 else sci(s["mass"])
        mw = "round-off" if abs(w["mass"]) < 1e-13 else sci(w["mass"])
        L.append(f"{HEAD[sc]} & {sci(s['err'])} & {s['order']:.2f} & {ms} & {sci(w['err'])} & "
                 f"{w['order']:.2f} & {mw} \\\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    write("tab_verif", L)


# ------------------------------------------------------------------ exact solution
def tab_exact(speeds=(200, 320, 380, 395, 405, 420, 460, 500, 600)):
    L = [r"\begin{tabular}{rlcrrrrr}", r"\toprule",
         r"$V$ & regime & $M_b$ or $M_{\rm sh}$ & $p_1 - p_0$ & $p_b - p_0$ & $p_2 - p_0$ & $\dot m$ & $D$ \\",
         r"{[km/h]} & & & [Pa] & [Pa] & [Pa] & [kg/s] & [kN] \\", r"\midrule"]
    for v in speeds:
        e = exact_tube(v)
        sub = e["regime"] == "subcritical"
        mach = f"$M_b$ = {e['M_body']:.3f}" if sub else f"$M_{{\\rm sh}}$ = {e['M_shock']:.3f}"
        L.append(f"{v} & {'subcritical' if sub else 'choked'} & {mach} & {num(e['p1'] - P0)} & "
                 f"{num(e['p_body'] - P0)} & {num(e['p2'] - P0)} & {e['mass_flow']:.1f} & "
                 f"{e['drag'] / 1e3:.2f} \\\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    write("tab_exact", L)


# ------------------------------------------------------------------ long tube, by scheme
def finest(speeds, choices=(0.5, 1, 2, 4)):
    for dx in choices:
        if all(load(tube_tag(v, sc, dx)) is not None for v in speeds for sc in SCHEMES):
            return dx
    return None


def tab_tube(speeds=(320, 380, 395, 420, 460, 600)):
    dx = 2                                         # the baseline grid of the paper
    L = [r"\begin{tabular}{rlrrrrr}", r"\toprule",
         r"$V$ [km/h] & quantity & exact & " + " & ".join(HEAD[s] for s in SCHEMES) + r" \\", r"\midrule"]
    for v in speeds:
        e = exact_tube(v)
        m = {}
        for sc in SCHEMES:
            d = load(tube_tag(v, sc, dx))
            m[sc] = None if d is None or d["meta"]["failed_at"] is not None else tube_metrics(d)
        rows = [(r"$p_1 - p_0$ [Pa]", e["p1"] - P0, "p_ahead", "{:.0f}", 1.0),
                (r"$p_b - p_0$ [Pa]", e["p_body"] - P0, "p_body", "{:.0f}", 1.0),
                (r"$p_2 - p_0$ [Pa]", e["p2"] - P0, "p_behind", "{:.0f}", 1.0),
                (r"$D$ [kN]", e["drag"] / 1e3, "drag", "{:.2f}", 1e-3)]
        for k, (lab, ex, key, fmt, scale) in enumerate(rows):
            cells = [num(m[sc][key] * scale, fmt) + dagger(m[sc], key) if m[sc] else "broke down" for sc in SCHEMES]
            L.append((f"{v}" if k == 0 else "") + f" & {lab} & {num(ex, fmt)} & " + " & ".join(cells) + r" \\")
        if v != speeds[-1]:
            L.append(r"\addlinespace")
    L += [r"\bottomrule", r"\end{tabular}"]
    write("tab_tube", L)
    return dx


# ------------------------------------------------------------------ long tube, by cell size
def tab_conv(cases=((395, "hllc"), (395, "moc-cubic"), (395, "moc-linear"), (600, "hllc"),
                    (600, "moc-cubic"), (600, "moc-cubiclim")), dxs=(4, 2, 1, 0.5)):
    """One 'exact' row per speed, then the schemes by cell size.  A double dagger marks a
    run at a subcritical speed that has left the subsonic solution (supersonic wake)."""
    L = [r"\begin{tabular}{rlrrrrr}", r"\toprule",
         r"$V$ [km/h] & scheme & cell size [m] & $p_1 - p_0$ [Pa] & $p_b - p_0$ [Pa] & $p_2 - p_0$ [Pa] & $D$ [kN] \\",
         r"\midrule"]
    speeds = []
    for v, _ in cases:
        if v not in speeds:
            speeds.append(v)
    for iv, v in enumerate(speeds):
        e = exact_tube(v)
        sub = e["regime"] == "subcritical"
        L.append(f"{v} & exact & & {num(e['p1'] - P0)} & {num(e['p_body'] - P0)} & "
                 f"{num(e['p2'] - P0)} & {num(e['drag'] / 1e3, '{:.2f}')} \\\\")
        for sc in [c for u, c in cases if u == v]:
            first = True
            for dx in dxs:
                d = load(tube_tag(v, sc, dx))
                if d is None:
                    continue
                head = (f" & {HEAD[sc]}" if first else " &") + f" & {dx:g} & "
                if d["meta"]["failed_at"] is not None:
                    L.append(head + r"\multicolumn{4}{c}{broke down at " + f"{d['meta']['failed_at']:.1f} s" + r"} \\")
                else:
                    m = tube_metrics(d)
                    left = r"$^{\ddagger}$" if sub and m["p_behind"] < -5000.0 else ""
                    L.append(head + f"{num(m['p_ahead'])}{dagger(m, 'p_ahead')} & "
                             f"{num(m['p_body'])}{dagger(m, 'p_body')} & "
                             f"{num(m['p_behind'])}{dagger(m, 'p_behind')} & "
                             f"{num(m['drag'] / 1e3, '{:.2f}')}{left} \\\\")
                first = False
        if iv < len(speeds) - 1:
            L.append(r"\addlinespace")
    L += [r"\bottomrule", r"\end{tabular}"]
    write("tab_conv", L)


# ------------------------------------------------------------------ exact start, two grids
def frame_rows():
    T = ROOT / "data" / "tables"
    rows = []
    for tag in ("420", "460", "600"):
        f = T / f"frame_test_vehicle_{tag}.json"
        if f.exists():
            rows += json.loads(f.read_text())["vehicle"]
    return rows


def frame_mean(r, key, t0=5.0, t1=9.0):
    """Mean from t0 to t1 after the start, as in frame_test.py summary."""
    h = [x[key] for x in r["hist"] if t0 - 1e-9 <= x["t"] <= t1 + 1e-9]
    return float(np.mean(h)) if h and r["failed_at"] is None else None


def tab_frames(speeds=(420, 460, 600)):
    rows = [r for r in frame_rows() if r["start"] == "exact" and r["dx"] == 2.0 and r["n_iter"] == 3]
    get = lambda v, frame, sc: next((r for r in rows if r["speed_kmh"] == v and r["frame"] == frame
                                     and r["scheme"] == sc), None)
    L = [r"\begin{tabular}{rllrrrrr}", r"\toprule",
         r"$V$ [km/h] & grid & quantity & exact & " + " & ".join(HEAD[s] for s in SCHEMES) + r" \\", r"\midrule"]
    data = {}
    for v in speeds:
        e = exact_tube(v)
        xi_ex = exact_shock_xi(v)
        spec = [("tunnel", "tunnel", r"$D$ [kN]", e["drag"] / 1e3, lambda r: frame_mean(r, "drag") / 1e3, "{:.2f}"),
                ("vehicle", "vehicle", r"$D$ [kN]", e["drag"] / 1e3, lambda r: frame_mean(r, "drag") / 1e3, "{:.2f}"),
                ("", "vehicle", r"$\xi_{\rm j}$ [m]", xi_ex, lambda r: frame_mean(r, "xi_rear"), "{:.1f}"),
                ("", "vehicle", r"$\Delta\dot m$ [\%]", 0.0,
                 lambda r: 100.0 * (frame_mean(r, "md_behind") / frame_mean(r, "md_body") - 1.0), "{:+.1f}"),
                ("", "vehicle", r"$p_2 - p_0$ [Pa]", e["p2"] - P0, lambda r: frame_mean(r, "p_behind"), "{:.0f}")]
        for k, (glab, frame, qlab, ex, fun, fmt) in enumerate(spec):
            cells = []
            for sc in SCHEMES:
                r = get(v, frame, sc)
                if r is None:
                    cells.append(NA)
                elif r["failed_at"] is not None:
                    cells.append("broke down")
                else:
                    val = fun(r)
                    data[f"{v}_{frame}_{sc}_{k}"] = val
                    txt = num(val, fmt)
                    cells.append(txt.replace("+", "") if float(fmt.format(val)) == 0 else txt.replace("+", "$+$"))
            exs = num(ex, fmt).replace("+", "") if ex is not None else NA
            L.append((f"{v}" if k == 0 else "") + f" & {glab} & {qlab} & {exs} & " + " & ".join(cells) + r" \\")
        if v != speeds[-1]:
            L.append(r"\addlinespace")
    L += [r"\bottomrule", r"\end{tabular}"]
    write("tab_frames", L)
    (ROOT / "data" / "tables" / "frames_summary.json").write_text(json.dumps(data, indent=1))


def exact_shock_xi(v, l_tail=20.0, a_t=19.5, a_v=9.0):
    """Distance of the exact tail shock from the tail tip: where the free area is A_sh on
    the smooth-step tail of Eq. (5)."""
    e = exact_tube(v)
    if e["regime"] == "subcritical":
        return None
    target = (a_t - e["A_shock"]) / a_v                  # s(r) = 3 r^2 - 2 r^3
    lo, hi = 0.0, 1.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if 3 * mid ** 2 - 2 * mid ** 3 < target:
            lo = mid
        else:
            hi = mid
    return l_tail * 0.5 * (lo + hi)


# ------------------------------------------------------------------ closed tunnel
def closed(case, sc, dx, v=None):
    return load(case + (f"_v{v:g}" if v else "") + f"_{sc}_dx{dx:g}")


def closed_row(case, v, dx):
    h = closed(case, "hllc", dx, v)
    out = {}
    if h is not None and "mach_rel_max" in h:
        t, M = h["t"], h["mach_rel_max"]
        over = t[M >= 1.0]
        out["hllc"] = dict(mach=float(np.max(M)), t_sonic=float(over[0]) if over.size else None,
                           peak=float(np.max(h["T5_p"]) - P0), mass=float(np.max(np.abs(h["mass"] - h["mass"][0])) / h["mass"][0]),
                           energy=float(np.max(np.abs(h["energy"] - h["energy"][0] - h["work"])) / h["energy"][0]))
    for sc in SCHEMES[1:]:
        d = closed(case, sc, dx, v)
        if d is None:
            continue
        dm = (d["mass"] - d["mass"][0]) / d["mass"][0]
        k = int(np.argmax(np.abs(dm)))
        out[sc] = dict(failed=d["meta"]["failed_at"], mass=float(dm[k]), peak=float(np.max(d["T5_p"]) - P0),
                       energy=float(np.max(np.abs(d["energy"] - d["energy"][0] - d["work"])) / d["energy"][0]))
    return out


def tab_closed(dx=2):
    L = [r"\begin{tabular}{lrrrrrrr}", r"\toprule",
         r" & & \multicolumn{3}{c}{Finite volume (HLLC)} & \multicolumn{3}{c}{Largest change of the air mass [\%]} \\",
         r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}",
         r"Friction & top speed & largest & $M \ge 1$ & highest $p - p_0$ & MoC, & MoC, & MoC, \\",
         r" & [km/h] & Mach no. & from [s] & at T5 [kPa] & cubic & limited cubic & linear \\", r"\midrule"]
    data = {}
    for fric, c0, c1 in ((False, "thermo1", "fast1"), (True, "thermo3", "fast3")):
        speeds = [(320, c0, None)] + [(v, c1, v) for v in (350, 380, 420, 500, 600)]
        first = True
        for v, case, opt in speeds:
            r = closed_row(case, opt, dx)
            if not r:
                continue
            data[f"{'fric' if fric else 'nofric'}_{v}"] = r
            h = r.get("hllc")
            cells = []
            for sc in SCHEMES[1:]:
                m = r.get(sc)
                if m is None:
                    cells.append(NA)
                elif m["failed"] is not None:
                    cells.append(f"broke down, {m['failed']:.0f} s")
                else:
                    pc = 100 * m["mass"]
                    cells.append(num(pc, "{:.0f}" if abs(pc) >= 10 else "{:.1f}" if abs(pc) >= 0.1 else "{:.3f}"))
            L.append(("with" if fric and first else "without" if first else "") + f" & {v} & " +
                     (f"{h['mach']:.2f} & {num(h['t_sonic'], '{:.1f}') if h['t_sonic'] is not None else NA} & "
                      f"{h['peak'] / 1e3:.2f}" if h else f"{NA} & {NA} & {NA}") + " & " + " & ".join(cells) + r" \\")
            first = False
        if not fric:
            L.append(r"\addlinespace")
    L += [r"\bottomrule", r"\end{tabular}"]
    write("tab_closed", L)
    (ROOT / "data" / "tables").mkdir(exist_ok=True)
    (ROOT / "data" / "tables" / "closed_summary.json").write_text(json.dumps(data, indent=1))

# ------------------------------------------------------------------ the 1998 benchmark
def bench_values(d):
    t = d["t"]
    cruise = (t > 75.0) & (t < 100.0)
    md = np.array([-d[f"V{k}_mdot_rel"][cruise] for k in (1, 2, 3, 4)])
    spread = float(np.max((md.max(axis=0) - md.min(axis=0)) / md.mean(axis=0)))
    return dict(peak=float(np.max(d["T5_p"]) - P0), low=float(np.min(d["T1_p"]) - P0),
                mass=float(np.max(np.abs(d["mass"] - d["mass"][0])) / d["mass"][0]),
                energy=float(np.max(np.abs(d["energy"] - d["energy"][0] - d["work"])) / d["energy"][0]),
                spread=spread)


def tab_bench(dxs=(4, 2, 1)):
    L = [r"\begin{tabular}{llrrrcc}", r"\toprule",
         r"Case & scheme & cell size & highest $p - p_0$ & lowest $p - p_0$ & mass & energy \\",
         r" & & [m] & at T5 [Pa] & at T1 [Pa] & change & error \\", r"\midrule"]
    data = {}
    for case, lab in (("thermo1", "no friction"), ("thermo3", "friction")):
        first = True
        for sc in SCHEMES:
            for dx in dxs:
                d = closed(case, sc, dx)
                if d is None:
                    continue
                b = bench_values(d)
                data[f"{case}_{sc}_dx{dx:g}"] = b
                rnd = lambda x: "round-off" if x < 1e-12 else sci(x)
                L.append((lab if first else "") + f" & {HEAD[sc]} & {dx:g} & {num(b['peak'])} & {num(b['low'])} & "
                         f"{rnd(b['mass'])} & {rnd(b['energy'])} \\\\")
                first = False
        if case == "thermo1":
            L.append(r"\addlinespace")
    L += [r"\bottomrule", r"\end{tabular}"]
    write("tab_bench", L)
    (ROOT / "data" / "tables").mkdir(exist_ok=True)
    (ROOT / "data" / "tables" / "bench_summary.json").write_text(json.dumps(data, indent=1))


if __name__ == "__main__":
    tab_bench()
    tab_verif()
    tab_exact()
    print("long-tube table at cell size", tab_tube(), "m")
    tab_conv()
    tab_frames()
    tab_closed()
