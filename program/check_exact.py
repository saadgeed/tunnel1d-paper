"""Checks of both schemes against exact solutions.

    python check_exact.py            all three checks
    python check_exact.py sod wave   only the named ones (sod | wave | vehicle)

Prints one table per check; writes them to ../data/checks/check_exact_<names>.txt
and .json (for example check_exact_sod_wave.json, which Table 1 and Fig. 4 read).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from tunnel1d import FVSolver, MoCSolver, cases, run
from tunnel1d.exact import riemann_exact, simple_wave_exact, vehicle_steady

OUT = Path(__file__).resolve().parent.parent / "data" / "checks"
LINES = []


def say(text=""):
    print(text, flush=True)
    LINES.append(text)


def order(errs, hs):
    return [float("nan")] + [np.log(errs[i - 1] / errs[i]) / np.log(hs[i - 1] / hs[i])
                             for i in range(1, len(errs))]


SCHEMES = {
    "HLLC": lambda c, n: FVSolver(c, n),
    "MoC linear": lambda c, n: MoCSolver(c, n, interp="linear"),
    "MoC cubic": lambda c, n: MoCSolver(c, n, interp="cubic"),
    "MoC limited cubic": lambda c, n: MoCSolver(c, n, interp="cubic-limited"),
}
DATA = {}


def check_sod():
    say("== 1. Shock tube (Sod), density error in the L1 norm at t = 0.2 ==")
    case = cases.sod()
    g = case.gas.gamma
    say(f"{'scheme':18s} {'cells':>6s} {'L1 error':>11s} {'order':>6s} {'mass change':>12s}")
    for name, make in SCHEMES.items():
        errs, hs = [], []
        for nx in (100, 200, 400, 800):
            s = make(case, nx)
            m0 = s.mass()
            out = run(s, dt_out=1.0)
            rho_ex, _, _ = riemann_exact((1.0, 0.0, 1.0), (0.125, 0.0, 0.1), g,
                                         (out["x"] - 0.5) / case.t_end)
            errs.append(float(np.mean(np.abs(out["rho"] - rho_ex))))
            hs.append(1.0 / nx)
            dm = (s.mass() - m0) / m0
            o = order(errs, hs)[-1]
            say(f"{name:18s} {nx:6d} {errs[-1]:11.3e} {o:6.2f} {dm:12.2e}")
            DATA.setdefault("sod", {}).setdefault(name, []).append(
                dict(nx=nx, h=1.0 / nx, err=errs[-1], order=o, mass=dm))
    say()


def check_wave():
    say("== 2. Smooth pressure wave of 2 kPa travelling 1 km, closed tube ==")
    say("   pressure error in the L1 norm, as a fraction of the wave amplitude")
    case = cases.simple_wave()
    g = case.gas.gamma
    rho0 = case.gas.density(case.p0, case.T0)
    amp = None
    say(f"{'scheme':18s} {'dx [m]':>7s} {'L1 error':>11s} {'order':>6s} {'mass change':>12s} {'time [s]':>9s}")
    for name, make in SCHEMES.items():
        errs, hs = [], []
        for nx in (100, 200, 400, 800, 1600, 3200):
            s = make(case, nx)
            m0 = s.mass()
            out = run(s, dt_out=10.0)
            _, _, p_ex = simple_wave_exact(out["x"], case.t_end, cases.simple_wave_u0,
                                           rho0, case.p0, g)
            amp = float(np.max(p_ex) - case.p0)
            # mean over the tube, scaled by the amplitude and by pulse width / tube length
            scale = amp * 2.0 * cases.SW["width"] / case.tunnel.length
            errs.append(float(np.mean(np.abs(out["p_field"] - p_ex))) / scale)
            hs.append(out["dx"])
            dm = (s.mass() - m0) / m0
            o = order(errs, hs)[-1]
            say(f"{name:18s} {out['dx']:7.2f} {errs[-1]:11.3e} {o:6.2f} {dm:12.2e} {out['wall_s']:9.1f}")
            DATA.setdefault("wave", {}).setdefault(name, []).append(
                dict(nx=nx, h=out["dx"], err=errs[-1], order=o, mass=dm, wall_s=out["wall_s"]))
    say(f"   wave amplitude {amp:.0f} Pa")
    say()


def check_vehicle():
    say("== 3. Vehicle at 100 m/s in a long frictionless tunnel (Rudolf 1998, table 6.2) ==")
    say("   pressure alongside the vehicle against the exact steady solution")
    case = cases.vehicle_steady()
    gas, veh = case.gas, case.vehicle
    _, _, p_body = vehicle_steady(gas.gamma, gas.R, case.p0, case.T0, 100.0,
                                  case.tunnel.area, case.tunnel.area - veh.area)
    drop = case.p0 - float(p_body)
    say(f"   exact pressure drop alongside the body: {drop:.1f} Pa of {case.p0:.0f} Pa")
    say(f"{'scheme':12s} {'dx [m]':>7s} {'body err':>9s} {'ramp err':>9s} {'ahead p':>9s} "
        f"{'ahead u':>9s} {'mass change':>12s} {'energy err':>11s} {'time [s]':>9s}")
    for name, make in SCHEMES.items():
        for dx in (4.0, 2.0, 1.0):
            nx = int(round(case.tunnel.length / dx))
            s = make(case, nx)
            m0, e0 = s.mass(), s.energy()
            out = run(s, dt_out=10.0)
            x, t = out["x"], case.t_end
            xi = x - case.x_tail(t)
            A = case.area(x, t)
            _, _, p_ex = vehicle_steady(gas.gamma, gas.R, case.p0, case.T0, 100.0,
                                        case.tunnel.area, A)
            body = (xi > veh.tail_len + 10.0) & (xi < veh.length - veh.nose_len - 10.0)
            ramps = (xi > 0.0) & (xi < veh.length) & ~body
            ahead = (xi > veh.length + 50.0) & (xi < veh.length + 250.0)
            e_body = float(np.max(np.abs(out["p_field"][body] - p_ex[body]))) / drop
            e_ramp = float(np.max(np.abs(out["p_field"][ramps] - p_ex[ramps]))) / drop
            p_ah = float(np.mean(out["p_field"][ahead])) - case.p0
            u_ah = float(np.mean(out["u"][ahead]))
            dm = (s.mass() - m0) / m0
            de = (s.energy() - e0 - s.work) / e0
            say(f"{name:12s} {dx:7.2f} {e_body:9.4f} {e_ramp:9.4f} {p_ah:9.2f} "
                f"{u_ah:9.3f} {dm:12.2e} {de:11.2e} {out['wall_s']:9.1f}")
    say("   body err, ramp err: largest pressure error as a fraction of the exact drop")
    say("   ahead p [Pa], ahead u [m/s]: mean over 50..250 m ahead of the nose (exact: 0, 0)")
    say("   energy err: (energy - start energy - work of the vehicle) / start energy")
    say()


if __name__ == "__main__":
    todo = sys.argv[1:] or ["sod", "wave", "vehicle"]
    for name in todo:
        {"sod": check_sod, "wave": check_wave, "vehicle": check_vehicle}[name]()
    OUT.mkdir(parents=True, exist_ok=True)
    tag = "_".join(todo)
    (OUT / f"check_exact_{tag}.txt").write_text("\n".join(LINES) + "\n", encoding="utf-8")
    (OUT / f"check_exact_{tag}.json").write_text(json.dumps(DATA, indent=1), encoding="utf-8")
