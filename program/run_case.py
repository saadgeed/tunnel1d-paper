"""Run one case with one scheme and save the result.

    python run_case.py thermo3 hllc 4
    python run_case.py thermo3 moc-cubic 4 --ramp 5        nose and tail of 5 m
    python run_case.py fast1 moc-linear 4 --speed 600      faster vehicle
    python run_case.py tube hllc 2 --speed 600             long tube, exact solution known

case   : thermo1 | thermo3 | fast1 | fast3 | tube      (see tunnel1d/cases.py)
scheme : hllc | moc-linear | moc-cubic | moc-cubiclim
dx     : cell size [m]

Writes ../data/runs/<name>_<scheme>_dx<dx>.npz, where <name> is the case
plus its options (thermo3_ramp5, fast1_v600 ...), and prints a short summary.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from tunnel1d import FVSolver, MoCSolver, cases, run

RUNS = Path(__file__).resolve().parent.parent / "data" / "runs"

SCHEMES = ("hllc", "moc-linear", "moc-cubic", "moc-cubiclim")
_INTERP = {"moc-linear": "linear", "moc-cubic": "cubic", "moc-cubiclim": "cubic-limited"}


def make_solver(scheme, case, nx, courant=None, iters=None, limiter=None):
    if scheme == "hllc":
        kw = {}
        if courant is not None:
            kw["cfl"] = courant
        if limiter is not None:
            kw["limiter"] = limiter
        return FVSolver(case, nx, **kw)
    kw = {"interp": _INTERP[scheme]}
    if courant is not None:
        kw["courant"] = courant
    if iters is not None:
        kw["n_iter"] = iters
    return MoCSolver(case, nx, **kw)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("case")
    ap.add_argument("scheme", choices=SCHEMES)
    ap.add_argument("dx", type=float)
    ap.add_argument("--ramp", type=float, default=None, help="nose and tail length [m]")
    ap.add_argument("--speed", type=float, default=None, help="top speed [km/h]")
    ap.add_argument("--accel", type=float, default=None, help="acceleration [m/s2]")
    ap.add_argument("--cf", type=float, nargs=2, default=None, metavar=("TUNNEL", "VEHICLE"),
                    help="skin-friction coefficients (tube case)")
    ap.add_argument("--t_hold", type=float, default=None, help="time at constant speed (tube case)")
    ap.add_argument("--length", type=float, default=None, help="tunnel length [m] (tube case)")
    ap.add_argument("--x0", type=float, default=None, help="start position of the tail tip [m] (tube case)")
    ap.add_argument("--t_end", type=float, default=None)
    ap.add_argument("--dt_out", type=float, default=0.1)
    ap.add_argument("--courant", type=float, default=None, help="Courant number of the scheme")
    ap.add_argument("--iters", type=int, default=None, help="MoC iterations per step")
    ap.add_argument("--limiter", default=None, help="slope limiter of the finite-volume scheme")
    ap.add_argument("--tag", default="", help="added to the file name")
    ap.add_argument("--window", type=float, nargs=4, default=None, metavar=("LO", "HI", "STEP", "DT"),
                    help="vehicle-fixed record: from LO to HI [m] from the tail tip, every STEP [m] and DT [s]")
    a = ap.parse_args()
    np.seterr(all="ignore")

    kw, name = {}, a.case
    if a.ramp is not None:
        kw["ramp"] = a.ramp
        name += f"_ramp{a.ramp:g}"
    if a.speed is not None:
        kw["speed_kmh"] = a.speed
        name += f"_v{a.speed:g}"
    if a.accel is not None:
        kw["accel"] = a.accel
        name += f"_a{a.accel:g}"
    if a.cf is not None:
        kw["cf_tunnel"], kw["cf_vehicle"] = a.cf
        name += "_fric"
    if a.t_hold is not None:
        kw["t_hold"] = a.t_hold
    if a.length is not None:
        kw["length"] = a.length
    if a.x0 is not None:
        kw["x0"] = a.x0
    case = getattr(cases, a.case)(**kw)
    nx = int(round(case.tunnel.length / a.dx))
    solver = make_solver(a.scheme, case, nx, a.courant, a.iters, a.limiter)
    if a.window:
        out = run(solver, t_end=a.t_end, dt_out=a.dt_out, window=tuple(a.window[:3]), dt_window=a.window[3])
    else:
        out = run(solver, t_end=a.t_end, dt_out=a.dt_out)

    flat = {k: out[k] for k in ("t", "mass", "energy", "work", "speed", "x_tail",
                                "mach_rel_max", "xi_mach", "x", "rho", "u", "p_field")}
    for k in ("win_xi", "win_t", "win_rho", "win_u", "win_p"):
        if k in out:
            flat[k] = out[k]
    for group in ("probes", "vprobes"):
        for n, d in out[group].items():
            for k, v in d.items():
                flat[f"{n}_{k}"] = v
    mt = case.motion.t
    veh, tu = case.vehicle, case.tunnel
    meta = dict(case=a.case, name=name, scheme=a.scheme, dx=out["dx"], nx=nx,
                steps=out["steps"], wall_s=out["wall_s"], failed_at=out["failed_at"],
                p0=case.p0, T0=case.T0, gamma=case.gas.gamma, R=case.gas.R,
                t_cruise=[mt[1], mt[2] if len(mt) > 2 else case.t_end], speed=case.motion.v[1],
                ramp=veh.nose_len, x_tail_end=case.x_tail(solver.t), t_final=solver.t,
                A_tunnel=tu.area, A_vehicle=veh.area, L_vehicle=veh.length,
                L_tunnel=tu.length, cf_tunnel=tu.cf, cf_vehicle=veh.cf,
                courant=solver.cfl, iters=getattr(solver, "n_iter", None), tag=a.tag)
    flat["meta"] = np.array(json.dumps(meta))
    RUNS.mkdir(parents=True, exist_ok=True)
    tag = f"{name}_{a.scheme}_dx{a.dx:g}" + (f"_{a.tag}" if a.tag else "")
    np.savez_compressed(RUNS / f"{tag}.npz", **flat)

    m, e, w = out["mass"], out["energy"], out["work"]
    print(f"{tag}: steps {out['steps']}, {out['wall_s']:.0f} s of computing")
    if out["failed_at"] is not None:
        print(f"  THE SCHEME BROKE DOWN at t = {out['failed_at']:.2f} s")
    print(f"  mass   : largest change {np.nanmax(np.abs(m - m[0])) / m[0]:.3e}, "
          f"end change {(m[-1] - m[0]) / m[0]:+.3e}")
    print(f"  energy : (E - E0 - work) / E0, largest {np.nanmax(np.abs(e - e[0] - w)) / e[0]:.3e}, "
          f"end {(e[-1] - e[0] - w[-1]) / e[0]:+.3e}")
    print(f"  largest Mach number relative to the vehicle alongside it: "
          f"{np.nanmax(out['mach_rel_max']):.3f}")
    for n in ("T1", "T5"):
        if n in out["probes"]:
            dp = out["probes"][n]["p"] - case.p0
            print(f"  {n}: pressure change min {np.nanmin(dp):+9.1f} Pa, "
                  f"max {np.nanmax(dp):+9.1f} Pa, end {dp[-1]:+9.1f} Pa")


if __name__ == "__main__":
    main()
