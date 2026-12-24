"""Runs either scheme and records the same outputs for both."""
from __future__ import annotations

import time

import numpy as np


def run(solver, t_end=None, dt_out=0.1, progress=False, window=(-150.0, 350.0, 2.0),
        dt_window=0.5):
    """March `solver` to t_end.  Every dt_out seconds of flow time record:

    t                        time
    mass, energy, work       total air mass [kg], total energy [J], and the
                             energy the vehicle has given to the air [J]
    probes[name]             rho, u, p at the fixed tunnel points
    vprobes[name]            rho, u, p, A and the mass flow relative to the
                             vehicle, rho (u - sp) A, at points moving with it
    mach_rel_max, xi_mach    largest Mach number relative to the vehicle
                             alongside it, and where (from the tail tip)

    Every dt_window seconds the fields in a window that moves with the vehicle
    (window = xi_min, xi_max, step, measured from the tail tip) are kept too:
    win_t, win_xi, win_rho, win_u, win_p.
    """
    case = solver.case
    t_end = case.t_end if t_end is None else t_end
    names = list(case.probes)
    xs = np.array([case.probes[n] for n in names], dtype=float)
    vnames = list(case.vehicle_probes)
    xis = np.array([case.vehicle_probes[n] for n in vnames], dtype=float)

    rec = {k: [] for k in ("t", "mass", "energy", "work", "speed", "x_tail",
                           "mach_rel_max", "xi_mach")}
    has_veh = case.vehicle is not None
    g = case.gas.gamma
    if has_veh:
        win_xi = np.arange(window[0], window[1] + 0.5 * window[2], window[2])
        on_veh = (win_xi >= 0.0) & (win_xi <= case.vehicle.length)
    win = {k: [] for k in ("t", "rho", "u", "p")}
    pr = {n: {"rho": [], "u": [], "p": []} for n in names}
    vp = {n: {"rho": [], "u": [], "p": [], "A": [], "mdot_rel": []} for n in vnames}

    def record():
        rec["t"].append(solver.t)
        rec["mass"].append(solver.mass())
        rec["energy"].append(solver.energy())
        rec["work"].append(solver.work)
        rec["speed"].append(case.speed(solver.t))
        rec["x_tail"].append(case.x_tail(solver.t))
        if has_veh:
            r, u, p = solver.sample(case.x_tail(solver.t) + win_xi)
            mrel = np.abs(u - case.speed(solver.t)) / np.sqrt(g * np.abs(p / r))
            k = int(np.nanargmax(np.where(on_veh, mrel, -1.0)))
            rec["mach_rel_max"].append(mrel[k]); rec["xi_mach"].append(win_xi[k])
            if not win["t"] or solver.t >= win["t"][-1] + dt_window - 1e-9:
                win["t"].append(solver.t)
                win["rho"].append(r.astype(np.float32)); win["u"].append(u.astype(np.float32))
                win["p"].append(p.astype(np.float32))
        else:
            rec["mach_rel_max"].append(0.0); rec["xi_mach"].append(0.0)
        if names:
            r, u, p = solver.sample(xs)
            for i, n in enumerate(names):
                pr[n]["rho"].append(r[i]); pr[n]["u"].append(u[i]); pr[n]["p"].append(p[i])
        if vnames:
            xq = case.x_tail(solver.t) + xis
            r, u, p = solver.sample(xq)
            A = case.area(xq, solver.t)
            sp = case.speed(solver.t)
            for i, n in enumerate(vnames):
                vp[n]["rho"].append(r[i]); vp[n]["u"].append(u[i]); vp[n]["p"].append(p[i])
                vp[n]["A"].append(A[i]); vp[n]["mdot_rel"].append(r[i] * (u[i] - sp) * A[i])

    record()
    next_out = dt_out
    wall0 = time.perf_counter()
    failed_at = None
    while solver.t < t_end - 1e-12:
        dt_stable = solver.stable_dt()
        rho, _, p = solver.state
        if not np.isfinite(dt_stable) or np.min(rho) <= 0.0 or np.min(p) <= 0.0:
            failed_at = solver.t              # the scheme has broken down
            break
        dt = min(dt_stable, t_end - solver.t)
        solver.step(dt)
        if solver.t >= next_out - 1e-12 or solver.t >= t_end - 1e-12:
            record()
            next_out += dt_out
            if progress and len(rec["t"]) % 200 == 0:
                print(f"   {solver.name}: t = {solver.t:8.2f} s  steps = {solver.steps}")
    wall = time.perf_counter() - wall0

    out = {k: np.array(v) for k, v in rec.items()}
    out["probes"] = {n: {k: np.array(v) for k, v in d.items()} for n, d in pr.items()}
    out["vprobes"] = {n: {k: np.array(v) for k, v in d.items()} for n, d in vp.items()}
    out["steps"], out["wall_s"], out["failed_at"] = solver.steps, wall, failed_at
    out["scheme"], out["nx"], out["dx"] = solver.name, solver.nx, solver.dx
    rho, u, p = solver.state
    out["x"], out["rho"], out["u"], out["p_field"] = solver.x.copy(), rho.copy(), u.copy(), p.copy()
    if has_veh:
        out["win_xi"], out["win_t"] = win_xi, np.array(win["t"])
        for k in ("rho", "u", "p"):
            out["win_" + k] = np.array(win[k])
    return out
