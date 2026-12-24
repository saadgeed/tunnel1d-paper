"""A first run: the vehicle of the paper in the long tunnel, with both kinds of scheme.

    python example.py              600 km/h on the 4 m grid, about three minutes
    python example.py 460 2        another speed [km/h] and cell size [m]

The vehicle is brought to speed and holds it for 20 s.  The script prints the
settled values (means over the last 4 s) of the finite-volume scheme and of the
characteristics scheme with limited cubic interpolation, beside the exact
solution.  Nothing is saved.
"""
import sys

import numpy as np

from paperlib import P0, V_CRIT_KMH, exact_tube, tube_metrics
from tunnel1d import FVSolver, MoCSolver, cases, run


def settled(solver, scheme, dx):
    """Run one scheme and return its settled values."""
    out = run(solver)
    d = {k: v for k, v in out.items() if isinstance(v, np.ndarray)}
    for name, rec in out["vprobes"].items():
        for k, v in rec.items():
            d[f"{name}_{k}"] = v
    d["meta"] = dict(scheme=scheme, dx=dx, speed=solver.case.motion.v[1],
                     failed_at=out["failed_at"])
    return tube_metrics(d)


def main():
    v = float(sys.argv[1]) if len(sys.argv) > 1 else 600.0
    dx = float(sys.argv[2]) if len(sys.argv) > 2 else 4.0
    np.seterr(all="ignore")
    case = cases.tube(speed_kmh=v)
    nx = int(round(case.tunnel.length / dx))
    x = exact_tube(v)
    print(f"vehicle at {v:g} km/h in the long tunnel, {dx:g} m grid "
          f"(critical speed {V_CRIT_KMH:.1f} km/h, exact solution: {x['regime']})")
    print("running the finite-volume scheme ...", flush=True)
    fv = settled(FVSolver(case, nx), "hllc", dx)
    print("running the characteristics scheme ...", flush=True)
    mc = settled(MoCSolver(cases.tube(speed_kmh=v), nx, interp="cubic-limited"), "moc-cubiclim", dx)

    rows = [("pressure ahead of the nose [Pa]", x["p1"] - P0, fv["p_ahead"], mc["p_ahead"], "9.0f"),
            ("pressure behind the tail   [Pa]", x["p2"] - P0, fv["p_behind"], mc["p_behind"], "9.0f"),
            ("mass flow past the vehicle [kg/s]", x["mass_flow"], fv["mdot_ahead"], mc["mdot_ahead"], "9.1f"),
            ("drag                       [kN]", x["drag"] / 1e3, fv["drag"] / 1e3, mc["drag"] / 1e3, "9.2f"),
            ("largest relative Mach number", np.nan, fv["mach_max"], mc["mach_max"], "9.2f")]
    print(f"\n{'':34}{'exact':>9}{'finite':>12}{'character-':>13}")
    print(f"{'':34}{'':>9}{'volume':>12}{'istics':>13}")
    for name, ex, a, b, fmt in rows:
        e = f"{'':>9}" if np.isnan(ex) else format(ex, fmt)
        print(f"{name:34}{e}{format(a, fmt):>12}{format(b, fmt):>13}")
    print("\n(pressures relative to the undisturbed 15 kPa; a scheme that broke down shows nan)")


if __name__ == "__main__":
    main()
