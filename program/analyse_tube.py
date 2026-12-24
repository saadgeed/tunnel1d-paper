"""Table of the long-tube runs against the exact solution.

    python analyse_tube.py            all runs found in ../data/runs
Writes ../data/tables/tube_metrics.csv and prints a summary.
"""
from __future__ import annotations

import csv

from paperlib import (RUNS, TABLES, SCHEMES, V_CRIT_KMH, M_K, P0, exact_tube, load,
                      tube_metrics)


def collect(prefix="tube_v", fric=False):
    rows = []
    for f in sorted(RUNS.glob(prefix + "*.npz")):
        tag = f.stem
        if ("_fric" in tag) != fric:
            continue
        d = load(tag)
        m = tube_metrics(d)
        m["tag"] = tag
        m["opt"] = d["meta"].get("tag", "")
        rows.append(m)
    return rows


def main():
    rows = collect()
    TABLES.mkdir(parents=True, exist_ok=True)
    keys = ["tag", "scheme", "dx", "speed_kmh", "opt", "failed_at", "p_ahead", "u_ahead", "M_in",
            "p_body", "M_body", "p_behind", "u_behind", "mdot_ahead", "mdot_body",
            "mdot_behind", "drag", "mach_max", "xi_mach",
            "p_ahead_drift", "p_body_drift", "p_behind_drift",
            "x_p_ahead", "x_M_in", "x_p_body", "x_M_body", "x_p_behind", "x_mdot", "x_drag"]
    for r in rows:
        s = exact_tube(r["speed_kmh"])
        r.update(x_p_ahead=s["p1"] - P0, x_M_in=s["M1"], x_p_body=s["p_body"] - P0,
                 x_M_body=s["M_body"], x_p_behind=s["p2"] - P0, x_mdot=s["mass_flow"],
                 x_drag=s["drag"])
    with open(TABLES / "tube_metrics.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k) for k in keys})

    print(f"critical Mach number {M_K:.4f}, critical speed {V_CRIT_KMH:.1f} km/h")
    dxs = sorted({r["dx"] for r in rows}, reverse=True)
    speeds = sorted({round(r["speed_kmh"]) for r in rows})
    for dx in dxs:
        print(f"\n=== cell size {dx:g} m ===")
        print(f"{'km/h':>5} {'scheme':13} {'p ahead':>9} {'(exact)':>9} {'p body':>9} {'(exact)':>9} "
              f"{'M body':>7} {'p behind':>9} {'(exact)':>9} {'mdot in':>8} {'mdot out':>8} "
              f"{'(exact)':>8} {'drag kN':>8} {'(exact)':>8} {'Mmax':>6}")
        for v in speeds:
            for sc in SCHEMES:
                rr = [r for r in rows if r["dx"] == dx and round(r["speed_kmh"]) == v
                      and r["scheme"] == sc and not r["opt"]]
                if not rr:
                    continue
                r = rr[0]
                if r["failed_at"] is not None:
                    print(f"{v:5d} {sc:13} broke down at t = {r['failed_at']:.1f} s")
                    continue
                print(f"{v:5d} {sc:13} {r['p_ahead']:9.1f} {r['x_p_ahead']:9.1f} {r['p_body']:9.1f} "
                      f"{r['x_p_body']:9.1f} {r['M_body']:7.3f} {r['p_behind']:9.1f} "
                      f"{r['x_p_behind']:9.1f} {r['mdot_ahead']:8.1f} {r['mdot_behind']:8.1f} "
                      f"{r['x_mdot']:8.1f} {r['drag'] / 1e3:8.2f} {r['x_drag'] / 1e3:8.2f} "
                      f"{r['mach_max']:6.2f}")
            print()


if __name__ == "__main__":
    main()
