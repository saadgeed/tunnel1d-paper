"""Does the result depend on the frame in which the grid is fixed?

    python frame_test.py shock            a single shock in a plain tube, three frames
    python frame_test.py vehicle 460      the choked vehicle at this speed on a grid that moves
                                          with it, and the control on a grid fixed in the tunnel
    python frame_test.py extras           other cell sizes and more iterations
    python frame_test.py tail             the tail shock of the exact solution in a plain tube
    python frame_test.py profile 460      the flow along the vehicle after 9 s on the moving grid
    python frame_test.py summary          settled values of the vehicle runs, from the saved files

Part "shock".  One shock that satisfies the jump conditions, in a tube of
constant cross-section, solved in three frames that differ by a constant speed:
    A   the gas ahead of the shock is at rest
    B   the gas ahead of the shock moves towards it faster than sound
        (u + a < 0 ahead of it), the shock still advances
    C   the shock is at rest
The exact solution is the same flow in all three.  Printed for each scheme:
the speed of the computed front, the error of the mass in the tube as a share
of the mass that has passed through the exact shock, and the pressure behind
the front.

Part "vehicle".  The vehicle of the paper at a choked speed, no friction.
The initial state is the exact solution, with the shock on the tail, or a
uniform flow.  The grid either moves with the vehicle (the vehicle stands
still and the air arrives at -V) or is fixed in the tunnel (the vehicle moves
at V).  Printed every second: where the supersonic zone ends, the drag from
the pressure on the nose and the tail, the pressure 100 m behind the tail,
and the mass flow relative to the vehicle behind it, alongside it and ahead.

Results go to ../data/tables/frame_test_<part>.json; the printed text is kept
beside them as frame_test_<part>.txt.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

import paperlib as P
from tunnel1d import FVSolver, MoCSolver
from tunnel1d.model import Case, Gas, Motion, Tunnel, Vehicle

OUT = Path(__file__).resolve().parent.parent / "data" / "tables" / "frame_test.json"
AIR = Gas()
G, R = AIR.gamma, AIR.R
P0, T0 = 15.0e3, 288.15
RHO0 = P0 / (R * T0)
A0 = float(np.sqrt(G * P0 / RHO0))
SCHEMES = (("hllc", None), ("moc-cubic", "cubic"), ("moc-cubiclim", "cubic-limited"), ("moc-linear", "linear"))


def solver(case, nx, interp, n_iter=3):
    return FVSolver(case, nx) if interp is None else MoCSolver(case, nx, interp=interp, n_iter=n_iter)


def march(sol, t_end, every=None, record=None):
    """March to t_end; returns the time of a breakdown, or None."""
    nxt = sol.t
    while True:
        if every is not None and sol.t >= nxt - 1e-12:
            record(sol)
            nxt += every
        if sol.t >= t_end - 1e-12:
            return None
        dt = sol.stable_dt()
        rho, _, p = sol.state
        if not np.isfinite(dt) or np.min(rho) <= 0.0 or np.min(p) <= 0.0:
            return sol.t
        sol.step(min(dt, t_end - sol.t))


# ---------------------------------------------------------------- one shock
def shock_state(pr):
    Ms = np.sqrt(1.0 + (G + 1.0) / (2.0 * G) * (pr - 1.0))
    r2 = RHO0 * (G + 1.0) * Ms * Ms / ((G - 1.0) * Ms * Ms + 2.0)
    s = Ms * A0
    return Ms, s, r2, s * (1.0 - RHO0 / r2), pr * P0


def one_shock(pr, frame, interp, dx=2.0, length=1200.0, x0=600.0, travel=200.0):
    Ms, s, r2, u2, p2 = shock_state(pr)
    U = {"A": 0.0, "B": -0.5 * (1.0 + Ms) * A0, "C": -s}[frame]

    def init(x):
        left = np.asarray(x) < x0
        return np.where(left, r2, RHO0), np.where(left, u2 + U, U), np.where(left, p2, P0)

    t_end = travel / s
    case = Case("shock", AIR, Tunnel(length, 1.0, left="zero_gradient", right="zero_gradient"),
                p0=P0, T0=T0, t_end=t_end, initial=init)
    nx = int(round(length / dx))
    sol = solver(case, nx, interp)
    xs = np.linspace(0.0, length, nx + 1)
    xs = 0.5 * (xs[:-1] + xs[1:]) if interp is None else sol.x
    m0, ts, xf = sol.mass(), [], []

    def front(s_):
        p = s_.state[2]
        k = np.where((p[:-1] - 0.5 * (P0 + p2)) * (p[1:] - 0.5 * (P0 + p2)) <= 0.0)[0]
        ts.append(s_.t)
        xf.append(xs[k[-1]] + (0.5 * (P0 + p2) - p[k[-1]]) / (p[k[-1] + 1] - p[k[-1]]) * dx if k.size else np.nan)

    failed = march(sol, t_end, every=t_end / 200.0, record=front)
    out = dict(pr=pr, Ms=float(Ms), frame=frame, speed_exact=float(s + U), failed_at=failed)
    if failed is None:
        ts, xf = np.array(ts), np.array(xf)
        half = ts >= 0.5 * ts[-1]
        p = sol.state[2]
        sel = (xs > xf[-1] - 50.0) & (xs < xf[-1] - 20.0)
        out.update(speed=float(np.polyfit(ts[half], xf[half], 1)[0]),
                   mass_error=float((sol.mass() - m0 - (r2 * (u2 + U) - RHO0 * U) * sol.t) / (RHO0 * s * sol.t)),
                   p_behind=float(np.mean(p[sel]) / p2), p_max=float(np.max(p) / p2),
                   u_plus_a_ahead=float(U + A0))
    return out


def part_shock(res):
    print("=" * 110)
    print("A single shock in a plain tube, three frames (2 m grid unless noted)")
    print("=" * 110)
    print(f"sound speed ahead of the shock {A0:.1f} m/s; the shock travels 200 m in frame A")
    rows = []
    for frame in "ABC":
        for pr in (1.2, 2.0, 5.0, 10.0):
            for name, interp in SCHEMES:
                r = one_shock(pr, frame, interp)
                r["scheme"], r["dx"] = name, 2.0
                rows.append(r)
                head = f"frame {frame}  pressure ratio {pr:4.1f} (shock Mach number {r['Ms']:.3f})  {name:13s}"
                if r["failed_at"] is not None:
                    print(f"{head}: exact speed {r['speed_exact']:+7.1f} m/s; broke down at {r['failed_at']:.4f} s")
                else:
                    print(f"{head}: exact speed {r['speed_exact']:+7.1f}, computed {r['speed']:+7.1f} m/s; "
                          f"mass error {100 * r['mass_error']:+6.2f} % of the mass through the shock; "
                          f"pressure behind / exact {r['p_behind']:.4f}, highest {r['p_max']:.4f}")
    print("\nframe A and B on the 1 m grid (does the error fall with the grid?):")
    for frame in "AB":
        for pr in (5.0, 10.0):
            for name, interp in SCHEMES[2:]:
                r = one_shock(pr, frame, interp, dx=1.0)
                r["scheme"], r["dx"] = name, 1.0
                rows.append(r)
                print(f"frame {frame}  pressure ratio {pr:4.1f}  {name:13s}: exact speed {r['speed_exact']:+7.1f}, "
                      f"computed {r['speed']:+7.1f} m/s; mass error {100 * r['mass_error']:+6.2f} %")
    res["shock"] = rows


def tail_shock(v_kmh, frame, interp, dx=2.0, length=1200.0, x0=600.0):
    """The shock that stands on the tail in the exact solution at this speed, taken
    out of the vehicle and put into a plain tube.  frame 'tunnel': the gas moves as
    the tunnel sees it, so that the shock travels at +V; frame 'rest': the gas ahead
    of the shock is at rest."""
    ex = P.exact_tube(v_kmh)
    V, M1 = v_kmh / 3.6, ex["M_shock"]
    tl = 1.0 + 0.5 * (G - 1.0) * M1 * M1
    T1 = ex["T01"] / tl
    p1 = ex["p01"] * tl ** (-G / (G - 1.0))
    r1, a1 = p1 / (R * T1), float(np.sqrt(G * R * T1))
    w1 = M1 * a1                                         # speed of the gas towards the shock
    p2 = p1 * (1.0 + 2.0 * G / (G + 1.0) * (M1 * M1 - 1.0))
    r2 = r1 * (G + 1.0) * M1 * M1 / ((G - 1.0) * M1 * M1 + 2.0)
    w2 = w1 * r1 / r2
    U = V if frame == "tunnel" else w1                   # speed of the shock in this frame
    u1, u2 = U - w1, U - w2

    def init(x):
        left = np.asarray(x) < x0
        return np.where(left, r2, r1), np.where(left, u2, u1), np.where(left, p2, p1)

    t_end = 200.0 / w1
    case = Case("tailshock", AIR, Tunnel(length, 1.0, left="zero_gradient", right="zero_gradient"),
                p0=p1, T0=T1, t_end=t_end, initial=init)
    nx = int(round(length / dx))
    sol = solver(case, nx, interp)
    xs = np.linspace(0.0, length, nx + 1)
    xs = 0.5 * (xs[:-1] + xs[1:]) if interp is None else sol.x
    ts, xf, pm = [], [], 0.5 * (p1 + p2)

    def front(s_):
        p = s_.state[2]
        k = np.where((p[:-1] - pm) * (p[1:] - pm) <= 0.0)[0]
        ts.append(s_.t)
        xf.append(xs[k[-1]] + (pm - p[k[-1]]) / (p[k[-1] + 1] - p[k[-1]]) * dx if k.size else np.nan)

    failed = march(sol, t_end, every=t_end / 200.0, record=front)
    out = dict(speed_kmh=v_kmh, frame=frame, dx=dx, M_shock=float(M1), pressure_ratio=float(p2 / p1),
               speed_exact=float(U), u_plus_a_ahead=float(u1 + a1), failed_at=failed)
    if failed is None:
        ts, xf = np.array(ts), np.array(xf)
        half = ts >= 0.5 * ts[-1]
        out["speed"] = float(np.polyfit(ts[half], xf[half], 1)[0])
    return out


def part_tail(res):
    print("=" * 110)
    print("The tail shock of the exact solution in a plain tube, in two frames")
    print("=" * 110)
    rows = []
    for v in (420.0, 440.0, 460.0, 500.0, 600.0):
        for frame in ("rest", "tunnel"):
            for dx in ((2.0, 1.0) if v in (420.0, 600.0) else (2.0,)):
                for name, interp in SCHEMES:
                    r = tail_shock(v, frame, interp, dx=dx)
                    r["scheme"] = name
                    rows.append(r)
                    got = f"computed {r['speed']:+7.1f} m/s ({100 * (r['speed'] / r['speed_exact'] - 1):+6.1f} %)" \
                        if r["failed_at"] is None else f"broke down at {r['failed_at']:.4f} s"
                    print(f"{v:g} km/h, shock Mach number {r['M_shock']:.3f}, pressure ratio {r['pressure_ratio']:.2f}, "
                          f"frame {frame:6s}, {dx:g} m, u + a ahead {r['u_plus_a_ahead']:+7.1f} m/s, {name:13s}: "
                          f"exact speed {r['speed_exact']:+7.1f}, {got}")
    res["tail"] = rows


def part_summary():
    """The settled values of the vehicle runs: means from 5 to 9 s.  The values are
    constant from 2 s on; from about 10 s the ends of the window begin to act on the
    vehicle in the characteristics runs, so the last seconds are left out."""
    T = OUT.parent
    rows = []
    for tag in ("420", "460", "600", "extras"):
        f = T / f"frame_test_vehicle_{tag}.json"
        if f.exists():
            rows += json.loads(f.read_text())["vehicle"]
    print("=" * 110)
    print("Vehicle runs: means from 5 to 9 s after the start")
    print("=" * 110)
    for r in rows:
        h = [x for x in r["hist"] if 5.0 - 1e-9 <= x["t"] <= 9.0 + 1e-9]
        ex = r["exact"]
        head = (f"{r['speed_kmh']:g} km/h, grid fixed in the {r['frame']:7s}, start {r['start']:7s}, {r['dx']:g} m, "
                f"{r['n_iter']} it., {r['scheme']:13s}: ")
        if r["failed_at"] is not None or not h:
            print(head + f"broke down at {r['failed_at']:.3f} s")
            continue
        m = lambda k: float(np.mean([x[k] for x in h]))
        d6, d10 = h[0]["drag"], h[-1]["drag"]
        print(head + f"jump {m('xi_rear'):7.1f} m, drag {m('drag') / 1e3:7.2f} kN ({100 * (m('drag') / ex['drag'] - 1):+7.1f} %; "
              f"5 s {d6 / 1e3:.2f}, 9 s {d10 / 1e3:.2f}), p behind {m('p_behind'):+8.0f} (exact {ex['p2']:+.0f}) Pa, "
              f"p ahead {m('p_ahead'):+6.0f} ({ex['p1']:+.0f}) Pa, mass flow behind / alongside {m('md_behind'):6.1f} / {m('md_body'):6.1f} "
              f"({100 * (m('md_behind') / m('md_body') - 1):+5.1f} %), ahead {m('md_ahead'):6.1f} kg/s, largest Mach {m('mach_max'):.2f}")


# ------------------------------------------------------------- the vehicle
XI = np.arange(-700.0, 520.0 + 0.25, 0.5)             # from the tail tip [m]


def vehicle_run(v_kmh, frame, interp, dx=2.0, t_run=12.0, start="exact", n_iter=3, quiet=False):
    """frame 'vehicle': the grid moves with the vehicle; 'tunnel': it is fixed in the tunnel."""
    V = v_kmh / 3.6
    ex = P.exact_tube(v_kmh)
    behind, ahead = 2000.0, 2000.0                       # room for the waves of a 12 s run
    travel = V * t_run if frame == "tunnel" else 0.0
    length = behind + 200.0 + ahead + travel
    x_tail0 = behind
    shift = V if frame == "vehicle" else 0.0

    def init(x):
        x = np.asarray(x, dtype=float)
        if start == "uniform":
            return np.full(x.shape, RHO0), np.full(x.shape, -shift), np.full(x.shape, P0)
        rho, u, p, _ = P.exact_profile(v_kmh, x - x_tail0)
        return rho, u - shift, p

    veh = Vehicle(length=200.0, area=9.0, perimeter=10.5, nose_len=20.0, tail_len=20.0, cf=0.0)
    case = Case("frame", AIR, Tunnel(length, 19.5, left="zero_gradient", right="zero_gradient"),
                p0=P0, T0=T0, t_end=t_run, vehicle=veh,
                motion=Motion(x_tail0, [], v0=(0.0 if frame == "vehicle" else V)), initial=init)
    sol = solver(case, int(round(length / dx)), interp, n_iter)
    hist = []

    def rec(s_):
        sp, xq = case.speed(s_.t), case.x_tail(s_.t) + XI
        r, u, p = s_.sample(xq)
        M = np.abs(u - sp) / np.sqrt(G * np.abs(p / r))
        sup = XI[M > 1.0]
        md = r * (sp - u) * case.area(xq, s_.t)
        k = lambda xi: int(round((xi - XI[0]) / 0.5))
        hist.append(dict(t=float(s_.t), xi_rear=float(sup[0]) if sup.size else float("nan"),
                         mach_max=float(np.nanmax(M)),
                         drag=float(np.sum(p * case.dAdx(xq, s_.t)) * 0.5),
                         p_behind=float(p[k(-100.0)] - P0), p_ahead=float(p[k(300.0)] - P0),
                         p_body=float(p[k(100.0)] - P0),
                         md_behind=float(md[k(-100.0)]), md_body=float(md[k(100.0)]), md_ahead=float(md[k(300.0)])))

    t0 = time.perf_counter()
    failed = march(sol, t_run, every=0.1, record=rec)
    sp, xq = case.speed(sol.t), case.x_tail(sol.t) + XI[::2]
    r, u, p = sol.sample(xq)
    prof = dict(xi=[float(a) for a in XI[::2]], p=[round(float(a), 1) for a in p],
                mach=[round(float(a), 4) for a in np.abs(u - sp) / np.sqrt(G * np.abs(p / r))],
                mdot=[round(float(a), 2) for a in r * (sp - u) * case.area(xq, sol.t)])
    out = dict(speed_kmh=v_kmh, frame=frame, dx=dx, start=start, n_iter=n_iter, failed_at=failed, hist=hist,
               profile=prof,
               exact=dict(drag=float(ex["drag"]), p2=float(ex["p2"] - P0), p1=float(ex["p1"] - P0),
                          mass_flow=float(ex["mass_flow"]), M_shock=float(ex["M_shock"])))
    if not quiet:
        h = hist[-1]
        mid = hist[len(hist) // 2]
        print(f"   t = {h['t']:5.2f} s: supersonic zone ends {h['xi_rear']:7.1f} m from the tail tip, "
              f"largest Mach {h['mach_max']:.2f}, drag {h['drag'] / 1e3:7.2f} kN (at {mid['t']:.1f} s: {mid['drag'] / 1e3:7.2f}), "
              f"p behind {h['p_behind']:+8.0f} Pa, p ahead {h['p_ahead']:+6.0f} Pa, "
              f"mass flow behind / alongside / ahead {h['md_behind']:6.1f} / {h['md_body']:6.1f} / {h['md_ahead']:6.1f} kg/s"
              + (f"; BROKE DOWN at {failed:.3f} s" if failed is not None else "")
              + f"   [{time.perf_counter() - t0:.0f} s]", flush=True)
    return out


def part_vehicle(res, speeds, extras):
    print("=" * 110)
    print("The choked vehicle: grid moving with the vehicle against grid fixed in the tunnel")
    print("=" * 110)
    rows = []
    for v in speeds:
        ex = P.exact_tube(v)
        print(f"\n{v:g} km/h. Exact: drag {ex['drag'] / 1e3:.2f} kN, p behind {ex['p2'] - P0:+.0f} Pa, p ahead {ex['p1'] - P0:+.0f} Pa, "
              f"mass flow {ex['mass_flow']:.1f} kg/s, Mach number ahead of the shock {ex['M_shock']:.3f}")
        for frame in ("vehicle", "tunnel"):
            for start in ("exact", "uniform"):
                if frame == "tunnel" and start == "uniform":
                    continue                              # that is the run of Section 6 itself
                for name, interp in SCHEMES:
                    print(f" grid fixed in the {frame}, start from the {start} state, {name}, 2 m:")
                    r = vehicle_run(v, frame, interp, start=start)
                    r["scheme"] = name
                    rows.append(r)
    if extras:
        print("\nOther grids and more iterations, grid moving with the vehicle, start from the exact state:")
    for v in ((460.0, 600.0) if extras else ()):
        for dx in (4.0, 1.0):
            for name, interp in (SCHEMES[0], SCHEMES[2], SCHEMES[3]):
                print(f" {v:g} km/h, {name}, {dx:g} m:")
                r = vehicle_run(v, "vehicle", interp, dx=dx)
                r["scheme"] = name
                rows.append(r)
        print(f" {v:g} km/h, moc-cubiclim, 2 m, 8 iterations:")
        r = vehicle_run(v, "vehicle", "cubic-limited", n_iter=8)
        r["scheme"] = "moc-cubiclim"
        rows.append(r)
        print(f" {v:g} km/h, grid fixed in the tunnel, moc-cubiclim, 2 m, 8 iterations:")
        r = vehicle_run(v, "tunnel", "cubic-limited", n_iter=8)
        r["scheme"] = "moc-cubiclim"
        rows.append(r)
    return rows


def main():
    """frame_test.py shock | vehicle [speed ...] | extras ; each writes its own file."""
    np.seterr(all="ignore")
    part, rest = (sys.argv[1] if len(sys.argv) > 1 else "shock"), sys.argv[2:]
    res = {}
    if part == "summary":
        part_summary()
        return
    if part == "shock":
        part_shock(res)
        tag = "shock"
    elif part == "tail":
        part_tail(res)
        tag = "tail"
    elif part == "profile":
        v = float(rest[0]) if rest else 460.0
        res["vehicle"] = []
        for name, interp in SCHEMES:
            print(f" {v:g} km/h, grid moving with the vehicle, start from the exact state, {name}, 2 m, 9 s:")
            r = vehicle_run(v, "vehicle", interp, t_run=9.0)
            r["scheme"] = name
            del r["hist"]
            res["vehicle"].append(r)
        tag = f"profile_{v:g}"
    elif part == "vehicle":
        speeds = [float(a) for a in rest] or [420.0, 460.0, 600.0]
        res["vehicle"] = part_vehicle(res, speeds, False)
        tag = "vehicle_" + "_".join(f"{v:g}" for v in speeds)
    else:
        res["vehicle"] = part_vehicle(res, [], True)
        tag = "vehicle_extras"
    OUT.with_name(f"frame_test_{tag}.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
