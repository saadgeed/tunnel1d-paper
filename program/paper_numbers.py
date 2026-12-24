"""The numbers quoted in the text of the paper that are not in one of its tables.

Every figure and table of the paper is written by `make_figures.py` and
`make_tables.py`.  This script prints the remaining numbers, section by section,
from the saved runs, so that each of them can be traced.

    python paper_numbers.py                 # everything
    python paper_numbers.py jump closed     # chosen parts

Parts: bench (5.3), settle (6.1 and Appendix B), below (6.2), choked (6.3),
jump (6.3), closed (7.2, 7.3), parts (Appendix C.1 and C.2).  The steady limit
with friction of Appendix C is in `steady_friction.py`, the band of onset speeds
in `onset_friction.py`, and the test of Section 6.5 in `frame_test.py`.
"""
import sys

import numpy as np

import paperlib as P
from paperlib import G, P0, A_T, load, exact_tube, tube_metrics

MOC = ("moc-cubic", "moc-cubiclim", "moc-linear")
ALL = ("hllc",) + MOC


def head(title):
    print("\n" + "=" * 100 + "\n" + title + "\n" + "=" * 100)


def onset(d):
    """Time and record index at which the largest relative Mach number first reaches 1."""
    i = np.where(d["mach_rel_max"] >= 1.0)[0]
    return (float(d["t"][i[0]]), int(i[0])) if len(i) else (None, None)


def window(d, k):
    """Profiles of one window record: xi, relative Mach number, u, p, vehicle speed."""
    xi = d["win_xi"]
    r, u, p = d["win_rho"][k], d["win_u"][k], d["win_p"][k]
    sp = float(np.interp(d["win_t"][k], d["t"], d["speed"]))
    return xi, (sp - u) / np.sqrt(G * p / r), u, p, sp


def hold_slices(d, hold, starts, width=4.0):
    """Means over slices of the run at constant speed (long tunnel)."""
    t, W, sp = d["t"], d["work"], d["meta"]["speed"]
    t0 = t[-1] - hold
    rows = []
    for a in starts:
        m = (t >= t0 + a) & (t < t0 + a + width) & np.isfinite(W)
        if m.sum() < 3:
            continue
        rows.append((a, float(np.mean(d["Vm_p"][m]) - P0), float(np.mean(d["Va_p"][m]) - P0),
                     float(np.mean(d["Vb_p"][m]) - P0), float(np.polyfit(t[m], W[m], 1)[0] / sp),
                     float(np.mean(d["mach_rel_max"][m]))))
    return rows


# ------------------------------------------------------------------ Section 5.3
def bench():
    head("Section 5.3 - the benchmark at 320 km/h (thermo3 with friction, thermo1 without)")
    for case in ("thermo3", "thermo1"):
        for dx in (4, 2):
            for sc in ALL:
                d = load(f"{case}_{sc}_dx{dx}")
                if d is None:
                    continue
                t = d["t"]
                M = d["mass"] / d["mass"][0] - 1.0
                line = (f"{case} {sc:13s} {dx} m: highest T5 {np.nanmax(d['T5_p']) - P0:7.1f} Pa, lowest T1 "
                        f"{np.nanmin(d['T1_p']) - P0:8.1f} Pa, largest mass change {np.nanmax(np.abs(M)):.1e}")
                if "V1_mdot_rel" in d and case == "thermo3":
                    tc = d["meta"]["t_cruise"]
                    m = (t > tc[0] + 2) & (t < tc[1])
                    q = np.array([d[f"V{i}_mdot_rel"][m] for i in (1, 2, 3, 4)])
                    spread = (q.max(axis=0) - q.min(axis=0)) / np.abs(q.mean(axis=0))
                    n = max(1, int(round(2.0 / (t[1] - t[0]))))
                    run = np.convolve(spread, np.ones(n) / n, mode="valid")
                    line += f"; spread of the relative mass flow V1..V4 at constant speed: mean {100 * spread.mean():.2f} %, largest 2-s mean {100 * run.max():.2f} %"
                print(line)
    a, b = load("thermo3_hllc_dx2"), load("thermo1_hllc_dx2")
    print(f"ratio of the pressures with and without friction (FV, 2 m): highest T5 "
          f"{(np.nanmax(a['T5_p']) - P0) / (np.nanmax(b['T5_p']) - P0):.0f}, lowest T1 "
          f"{(np.nanmin(a['T1_p']) - P0) / (np.nanmin(b['T1_p']) - P0):.0f}")


# ------------------------------------------------------------------ Section 6.1
def settle():
    head("Section 6.1 - runs with 60 s at constant speed (30 km tunnel, 2 m grid): slices of 4 s")
    print("columns: start of the slice after the speed is reached [s], p_b - p0, p_1 - p0, p_2 - p0 [Pa], drag [N], largest Mach number")
    for v, sc in ((395, "hllc"), (395, "moc-cubic"), (395, "moc-linear"), (405, "hllc"), (405, "moc-cubic"),
                  (405, "moc-cubiclim"), (420, "hllc"), (460, "hllc"), (500, "hllc")):
        d = load(f"tube_v{v}_{sc}_dx2_long")
        if d is None:
            print(f"{v} km/h {sc}: run not found")
            continue
        ex = exact_tube(v)
        to, _ = onset(d)
        note = "" if (to is None or ex["regime"] != "subcritical") else f"; Mach 1 reached {to - (d['t'][-1] - 60.0):.1f} s after the speed"
        print(f"{v} km/h {sc}: exact p_b {ex['p_body'] - P0:.0f}, p_1 {ex['p1'] - P0:.0f}, p_2 {ex['p2'] - P0:.0f} Pa, drag {ex['drag']:.0f} N{note}")
        for row in hold_slices(d, 60.0, (16, 26, 36, 46, 56)):
            print("     %2d  %9.1f %8.1f %10.1f %9.0f   %.3f" % row)


# ------------------------------------------------------------------ Section 6.2
def below():
    head("Section 6.2 - below the critical speed (long tunnel, 20 s at speed, last 4 s)")
    for v, dx in ((320, 2), (380, 2), (395, 4), (395, 2), (395, 1), (405, 2)):
        ex = exact_tube(v)
        suction = P0 - ex["p_body"]
        for sc in ALL:
            d = load(f"tube_v{v}_{sc}_dx{dx}")
            if d is None or d["meta"]["failed_at"] is not None:
                continue
            m = tube_metrics(d)
            sp = v / 3.6
            late = lambda k: P.late(d, k)
            # total pressure relative to the vehicle ahead of the nose, at mid-body, behind the tail
            pt = {}
            for n in ("Va", "Vm", "Vb"):
                p, r, u = late(n + "_p"), late(n + "_rho"), late(n + "_u")
                Mr = (sp - u) / np.sqrt(G * p / r)
                pt[n] = p * (1 + 0.5 * (G - 1) * Mr * Mr) ** (G / (G - 1))
            Mb, pb = ex["M_body"], ex["p_body"]
            pt_ex = pb * (1 + 0.5 * (G - 1) * Mb * Mb) ** (G / (G - 1))
            em = (m["mdot_body"] - ex["mass_flow"]) / ex["mass_flow"]
            et = (pt_ex - pt["Vm"]) / pt_ex
            pred = (-G * Mb ** 2 * em - (1 + (G - 1) * Mb ** 2) * et) / (1 - Mb ** 2) * pb
            err = m["p_body"] - (ex["p_body"] - P0)
            print(f"{v} km/h {dx} m {sc:13s}: error of p_b {err:8.1f} Pa = {100 * err / suction:6.2f} % of the suction "
                  f"(sensitivity relations with the run's own errors: {pred:8.1f} Pa); mass flow {100 * em:+.3f} %; "
                  f"loss of total pressure in the nose {pt['Va'] - pt['Vm']:6.1f} Pa, in the tail {pt['Vm'] - pt['Vb']:6.1f} Pa; "
                  f"drag {m['drag'] / 1e3:6.2f} kN; p_1 {m['p_ahead']:7.1f} Pa; largest Mach number {m['mach_max']:.3f}")


# ------------------------------------------------------------------ Section 6.3
def choked():
    head("Section 6.3 - from the critical speed upwards (long tunnel, 2 m grid, last 4 s)")
    for v in (420, 440, 460, 500, 550, 600):
        ex = exact_tube(v)
        for sc in ALL:
            d = load(f"tube_v{v}_{sc}_dx2")
            if d is None or d["meta"]["failed_at"] is not None:
                continue
            m = tube_metrics(d)
            print(f"{v} km/h {sc:13s}: p_1 {m['p_ahead']:8.1f} (exact {ex['p1'] - P0:7.1f}), p_b {m['p_body']:8.1f} ({ex['p_body'] - P0:8.1f}), "
                  f"p_2 {m['p_behind']:9.1f} ({ex['p2'] - P0:7.1f}) Pa, mass flow {m['mdot_body']:7.2f} ({ex['mass_flow']:7.2f}) kg/s, "
                  f"drag {m['drag'] / 1e3:7.2f} ({ex['drag'] / 1e3:6.2f}) kN, Mach at mid-body {m['M_body']:.3f}, largest {m['mach_max']:.3f}")
    d = load("tube_v600_hllc_dx2")
    xi, mr, u, p, sp = window(d, -1)
    ex = exact_tube(600)
    q = d["win_rho"][-1] * (sp - u) * (A_T - P.cases.tube(speed_kmh=600).vehicle.area_at(xi)) / ex["mass_flow"]
    off = xi[np.abs(q - 1.0) > 0.01]
    print(f"600 km/h FV: local mass flow rho (V - u) A / exact between {q.min():.3f} and {q.max():.3f}; more than 1 % off from "
          f"xi = {off.min():.0f} m to {off.max():.0f} m (tail tip at 0); Mach number above 1.05 from xi = {xi[mr > 1.05].min():.0f} to {xi[mr > 1.05].max():.0f} m, "
          f"largest {mr.max():.2f} (exact ahead of the shock {ex['M_shock'] if 'M_shock' in ex else float('nan'):.2f})")
    for dx in (4, 2, 1):                                  # Section 6.4: the same on the three grids
        d = load(f"tube_v600_hllc_dx{dx}")
        mf = np.abs(d["u"] - sp) / np.sqrt(G * d["p_field"] / d["rho"])
        print(f"600 km/h FV, {dx} m grid: largest Mach number relative to the vehicle in the last field {mf.max():.2f}")


def jump(v=460):
    head(f"Section 6.3 - the jump that ends the wake of the characteristics solutions, {v} km/h, 2 m grid")
    ex = exact_tube(v)
    for sc in MOC:
        d = load(f"tube_v{v}_{sc}_dx2_wide") or load(f"tube_v{v}_{sc}_dx2")
        x, r, u, p = d["x"], d["rho"], d["u"], d["p_field"]
        xt = d["x_tail"][-1]
        behind = x < xt - 50.0
        k = int(np.argmax(np.abs(np.diff(p[behind]))))
        xj = 0.5 * (x[k] + x[k + 1])
        mean = lambda a, lo, hi: float(np.mean(a[(x >= xj + lo) & (x <= xj + hi)]))
        pw, rw, uw = mean(p, 20, 100), mean(r, 20, 100), mean(u, 20, 100)        # wake side
        pb, rb, ub = mean(p, -100, -20), mean(r, -100, -20), mean(u, -100, -20)  # other side
        aw = np.sqrt(G * pw / rw)
        s_shock = uw + aw * np.sqrt(1.0 + (G + 1.0) / (2.0 * G) * (pb / pw - 1.0))
        s_mass = (rb * ub - rw * uw) / (rb - rw)
        s_mom = (rb * ub * ub + pb - rw * uw * uw - pw) / (rb * ub - rw * uw)
        m_in, m_out = -rw * uw * A_T, -rb * ub * A_T
        print(f"{sc}: jump {xt - xj:.0f} m behind the tail tip (wake {1e-3 * (xt - xj):.2f} km long); it falls behind at the vehicle speed "
              f"{v / 3.6:.1f} m/s\n   wake side: {pw:.0f} Pa, {rw:.4f} kg/m3, {uw:.1f} m/s (Mach {abs(uw - v / 3.6) / aw:.2f} relative to the vehicle); "
              f"other side: {pb:.0f} Pa, {rb:.4f} kg/m3, {ub:.1f} m/s; pressure ratio {pb / pw:.1f}\n"
              f"   speed of a shock with this pressure ratio {s_shock:+.0f} m/s; from the balance of mass {s_mass:+.0f} m/s; of momentum {s_mom:+.0f} m/s; the jump: 0\n"
              f"   mass flow into the jump {m_in:.1f} kg/s, out of it {m_out:.1f} kg/s: lost {m_in - m_out:.1f} kg/s = "
              f"{100 * (m_in - m_out) / ex['mass_flow']:.0f} % of the flow past the vehicle ({ex['mass_flow']:.1f} kg/s)")


# ------------------------------------------------------------------ Section 7
def closed():
    head("Sections 7.2 and 7.3 - closed tunnel with friction (fast3)")
    for v in (320, 350, 380, 420, 500, 600):
        for dx in (2, 1):
            fv = load(f"fast3_v{v}_hllc_dx{dx}") if v != 320 else load("thermo3_hllc_dx2")
            if fv is None or (v == 320 and dx == 1):
                continue
            ref = np.nanmax(fv["T5_p"]) - P0
            for sc in ALL:
                d = fv if sc == "hllc" else (load(f"fast3_v{v}_{sc}_dx{dx}") if v != 320 else load(f"thermo3_{sc}_dx2"))
                if d is None:
                    continue
                t, M = d["t"], d["mass"] / d["mass"][0]
                to, io = onset(d)
                tb, ts = d["meta"]["t_cruise"][1], d["meta"]["t_final"] - 30.0
                loss = lambda tt: 100 * (1 - np.interp(tt, t, M)) if tt <= t[-1] else np.nan
                pk = np.nanmax(d["T5_p"]) - P0
                tp = t[np.nanargmax(d["T5_p"])]
                line = f"{v} km/h {dx} m {sc:13s}: largest Mach {np.nanmax(d['mach_rel_max']):.2f}"
                if to is not None:
                    sup = t[np.where(d["mach_rel_max"] >= 1.0)[0][-1]]
                    line += f", Mach 1 from {to:.1f} s (vehicle at {d['speed'][io] * 3.6:.0f} km/h) to {sup:.1f} s"
                line += f"; highest T5 {pk:.0f} Pa ({100 * (pk / ref - 1):+.2f} % against FV) at {tp:.1f} s, brakes at {tb:.1f} s"
                if sc != "hllc":
                    line += f"; mass lost at the brakes {loss(tb):.1f} %, at the stop {loss(ts):.1f} %, at the end {100 * (1 - M[-1]):.1f} %"
                    if to is not None and t[-1] > ts:
                        line += f"; rate while moving {(loss(ts) - loss(to)) / (ts - to):.2f} %/s, after the stop {(100 * (1 - M[-1]) - loss(ts)) / (t[-1] - ts):.2f} %/s"
                    if d["meta"]["failed_at"] is not None:
                        line += f"; broke down at {d['meta']['failed_at']:.1f} s"
                print(line)
    d = load("fast3_v380_hllc_dx2")
    t, tc = d["t"], d["meta"]["t_cruise"]
    print("\n380 km/h, FV, 2 m, during the run at constant speed (V4 = 20 m ahead of the nose, V1 = 20 m behind the tail):")
    for tt in (tc[0] + 1, 41.0, 60.0, tc[1] - 0.2):
        k = int(np.argmin(np.abs(d["win_t"] - tt)))
        xi, mr, u, p, sp = window(d, k)
        f = lambda a, where: float(np.interp(where, xi, a))
        print(f"   t {d['win_t'][k]:5.1f} s: p 20 m ahead {f(p, 220) - P0:6.0f} Pa, 20 m behind {f(p, -20) - P0:6.0f} Pa, ratio {f(p, 220) / f(p, -20):.2f}; "
              f"air 20 m ahead {f(u, 220):.1f} m/s; relative Mach number arriving {f(mr, 220):.3f}, front end of the body {f(mr, 180):.2f}, rear end {f(mr, 20):.2f}")
    print("\n380 km/h: the flow past the standing vehicle at the end of the run")
    for sc in ALL:
        d = load(f"fast3_v380_{sc}_dx2")
        good = np.where(np.all(np.isfinite(d["win_p"]), axis=1))[0][-1]
        xi, mr, u, p, sp = window(d, good)
        mr = np.abs(mr)
        sup = xi[mr > 1.0]
        body = (xi >= 20) & (xi <= 180)
        print(f"   {sc:13s} t {d['win_t'][good]:.1f} s: largest Mach {mr.max():.2f} at xi {xi[np.argmax(mr)]:.0f} m; alongside the body at most {mr[body].max():.2f}; "
              + (f"supersonic from xi {sup.min():.0f} to {sup.max():.0f} m" if len(sup) else "subsonic everywhere")
              + f"; absolute pressure at the front end of the tunnel {d['T5_p'][np.isfinite(d['T5_p'])][-1]:.0f} Pa")
    print("\nbefore their own onset: largest difference of the end pressures against FV")
    for v in (380, 420):
        f = load(f"fast3_v{v}_hllc_dx2")
        for sc in MOC:
            d = load(f"fast3_v{v}_{sc}_dx2")
            to, _ = onset(d)
            m = d["t"] <= to
            dif = [np.max(np.abs(d[T][m] - np.interp(d["t"][m], f["t"], f[T]))) for T in ("T1_p", "T5_p")]
            print(f"   {v} km/h {sc:13s}: Mach 1 after {to:.1f} s ({onset(f)[0] - to:.1f} s before FV); T1 within {dif[0]:.0f} Pa, T5 within {dif[1]:.0f} Pa")
    for v in (420, 500, 600):
        d = load(f"fast3_v{v}_hllc_dx2")
        t, m = d["t"], d["mach_rel_max"]
        s = (t > d["meta"]["t_cruise"][1] - 8) & (t < d["meta"]["t_cruise"][1] - 1)
        print(f"   {v} km/h FV: largest step of the Mach record between two records {np.max(np.abs(np.diff(m[s]))):.3f}")


def parts():
    head("Appendix C - the parts of friction and of the closed ends")
    print("closed tunnel WITHOUT friction (fast1):")
    for v in (380, 420, 600):
        for sc in ALL:
            d = load(f"fast1_v{v}_{sc}_dx2")
            if d is None:
                continue
            t, M = d["t"], d["mass"] / d["mass"][0]
            to, io = onset(d)
            ts = d["meta"]["t_final"] - 30.0
            loss = lambda tt: 100 * (1 - np.interp(tt, t, M)) if tt <= t[-1] else np.nan
            line = f"   {v} km/h {sc:13s}: largest Mach {np.nanmax(d['mach_rel_max']):.2f}, highest T5 {np.nanmax(d['T5_p']) - P0:.0f} Pa, largest mass change {100 * np.nanmax(np.abs(M - 1)):.2f} %"
            if to is not None:
                sup = t[np.where(d["mach_rel_max"] >= 1.0)[0][-1]]
                line += f"; Mach 1 from {to:.1f} s (vehicle at {d['speed'][io] * 3.6:.0f} km/h) for {sup - to:.0f} s"
                if sc != "hllc" and t[-1] > ts:
                    line += f"; lost at the stop {loss(ts):.1f} %, at the end {100 * (1 - M[-1]):.1f} %, rate while moving {(loss(ts) - loss(to)) / (ts - to):.2f} %/s"
                if d["meta"]["failed_at"] is not None:
                    line += f"; broke down at {d['meta']['failed_at']:.1f} s"
            print(line)
    d = load("fast1_v380_hllc_dx2")
    k = int(np.argmin(np.abs(d["win_t"] - (d["meta"]["t_cruise"][0] + 1))))
    xi, mr, u, p, sp = window(d, k)
    print(f"   380 km/h FV, start of the run at speed: relative Mach number arriving {np.interp(220, xi, mr):.2f}, alongside the body {np.interp(100, xi, mr):.2f}")

    print("\nlong tunnel WITH friction (tube ... fric), 2 m grid, 20 s at speed:")
    for v in (320, 380, 420, 460, 600):
        d = load(f"tube_v{v}_fric_hllc_dx2")
        t, m = d["t"], d["mach_rel_max"]
        t0 = t[-1] - 20.0
        xi, mr, u, p, sp = window(d, -1)
        k1 = int(np.argmin(np.abs(d["win_t"] - (t0 + 1.0))))
        xi1, mr1, u1, p1, sp1 = window(d, k1)
        f = lambda a, where: float(np.interp(where, xi, a))
        f1 = lambda a, where: float(np.interp(where, xi1, a))
        print(f"   {v} km/h FV: largest Mach 1 s after the speed is reached {np.interp(t0 + 1, t, m):.3f}, at the end {m[-1]:.3f} (rise {m[-1] - np.interp(t0 + 1, t, m):.3f}); "
              f"arriving Mach number {f(mr, 220):.3f}, front end of the body {f(mr, 180):.2f}, rear end {f(mr, 20):.2f}; air 20 m ahead {f(u, 220):.1f} m/s; "
              f"pressure difference across the vehicle {f1(p1, 220) - f1(p1, -20):.0f} -> {f(p, 220) - f(p, -20):.0f} Pa")
    for v in (420, 460, 600):
        row = []
        for sc in ALL:
            d = load(f"tube_v{v}_fric_{sc}_dx2")
            if d is None or d["meta"]["failed_at"] is not None:
                row.append(f"{sc}: broke down" if d is not None else f"{sc}: no run")
                continue
            mm = tube_metrics(d)
            xi, mr, u, p, sp = window(d, -1)
            sup = xi[(mr > 1.0) & (xi < 100)]
            row.append(f"{sc}: p_1 {mm['p_ahead']:.0f} Pa, drag {mm['drag'] / 1e3:.2f} kN, largest Mach {mm['mach_max']:.2f}"
                       + (f", supersonic from xi {sup.min():.0f} to {sup.max():.0f} m, p at the tail tip {np.interp(0.0, xi, p) - P0:.0f} Pa" if len(sup) else ""))
        print(f"   {v} km/h: " + "; ".join(row))

    print("\nclosed tunnel WITH friction (fast3), FV: state at the onset (or at the end of the run at speed)")
    for v in (350, 380, 420, 500):
        d = load(f"fast3_v{v}_hllc_dx2")
        to, _ = onset(d)
        tt = to if to is not None else d["meta"]["t_cruise"][1] - 0.5
        k = int(np.argmin(np.abs(d["win_t"] - tt)))
        xi, mr, u, p, sp = window(d, k)
        print(f"   {v} km/h: {'onset' if to else 'no choking; end of the run at speed'} at {d['win_t'][k]:.1f} s, vehicle at {sp * 3.6:.0f} km/h: "
              f"arriving Mach number {np.interp(220, xi, mr):.3f}, front end of the body {np.interp(180, xi, mr):.2f}, rear end {np.interp(20, xi, mr):.2f}")


PARTS = dict(bench=bench, settle=settle, below=below, choked=choked, jump=jump, closed=closed, parts=parts)

if __name__ == "__main__":
    np.seterr(all="ignore")
    for name in (sys.argv[1:] or list(PARTS)):
        PARTS[name]()
