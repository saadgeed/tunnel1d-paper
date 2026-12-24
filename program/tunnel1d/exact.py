"""Exact solutions used to check both schemes."""
from __future__ import annotations

import numpy as np


# ---------------------------------------------------------------- shock tube
def riemann_exact(left, right, g, xi):
    """Exact solution of the Riemann problem (Toro, ch. 4).  left / right are
    (rho, u, p); xi = x / t.  Returns rho, u, p at xi."""
    rl, ul, pl = left
    rr, ur, pr = right
    al, ar = np.sqrt(g * pl / rl), np.sqrt(g * pr / rr)
    g1, g2 = (g - 1.0) / (2.0 * g), (g + 1.0) / (2.0 * g)

    def fk(p, rk, pk, ak):
        if p > pk:
            A, B = 2.0 / ((g + 1.0) * rk), (g - 1.0) / (g + 1.0) * pk
            q = np.sqrt(A / (p + B))
            return (p - pk) * q, q * (1.0 - 0.5 * (p - pk) / (p + B))
        pr_ = p / pk
        return 2.0 * ak / (g - 1.0) * (pr_ ** g1 - 1.0), pr_ ** (-g2) / (rk * ak)

    p = max(1e-8, 0.5 * (pl + pr))
    for _ in range(100):
        fl, dfl = fk(p, rl, pl, al)
        fr, dfr = fk(p, rr, pr, ar)
        dp = (fl + fr + ur - ul) / (dfl + dfr)
        p_new = max(1e-10, p - dp)
        if abs(p_new - p) < 1e-14 * p:
            p = p_new
            break
        p = p_new
    fl, _ = fk(p, rl, pl, al)
    fr, _ = fk(p, rr, pr, ar)
    us = 0.5 * (ul + ur) + 0.5 * (fr - fl)
    ps = p

    xi = np.asarray(xi, dtype=float)
    rho, u, pp = np.empty_like(xi), np.empty_like(xi), np.empty_like(xi)
    gm = (g - 1.0) / (g + 1.0)
    for i, s in enumerate(xi):
        if s <= us:                                    # left of the contact
            if ps > pl:                                # left shock
                sl = ul - al * np.sqrt(g2 * ps / pl + g1)
                if s <= sl:
                    rho[i], u[i], pp[i] = rl, ul, pl
                else:
                    rho[i] = rl * (ps / pl + gm) / (gm * ps / pl + 1.0)
                    u[i], pp[i] = us, ps
            else:                                      # left rarefaction
                shl = ul - al
                asl = al * (ps / pl) ** g1
                stl = us - asl
                if s <= shl:
                    rho[i], u[i], pp[i] = rl, ul, pl
                elif s >= stl:
                    rho[i], u[i], pp[i] = rl * (ps / pl) ** (1.0 / g), us, ps
                else:
                    c = 2.0 / (g + 1.0) + gm / al * (ul - s)
                    rho[i] = rl * c ** (2.0 / (g - 1.0))
                    u[i] = 2.0 / (g + 1.0) * (al + 0.5 * (g - 1.0) * ul + s)
                    pp[i] = pl * c ** (2.0 * g / (g - 1.0))
        else:                                          # right of the contact
            if ps > pr:
                sr = ur + ar * np.sqrt(g2 * ps / pr + g1)
                if s >= sr:
                    rho[i], u[i], pp[i] = rr, ur, pr
                else:
                    rho[i] = rr * (ps / pr + gm) / (gm * ps / pr + 1.0)
                    u[i], pp[i] = us, ps
            else:
                shr = ur + ar
                asr = ar * (ps / pr) ** g1
                str_ = us + asr
                if s >= shr:
                    rho[i], u[i], pp[i] = rr, ur, pr
                elif s <= str_:
                    rho[i], u[i], pp[i] = rr * (ps / pr) ** (1.0 / g), us, ps
                else:
                    c = 2.0 / (g + 1.0) - gm / ar * (ur - s)
                    rho[i] = rr * c ** (2.0 / (g - 1.0))
                    u[i] = 2.0 / (g + 1.0) * (-ar + 0.5 * (g - 1.0) * ur + s)
                    pp[i] = pr * c ** (2.0 * g / (g - 1.0))
    return rho, u, pp


# ---------------------------------------------------------------- smooth simple wave
def simple_wave_state(u, rho0, p0, g):
    """State of a right-running simple wave with particle velocity u in air
    that is at rest at (rho0, p0) far away."""
    a0 = np.sqrt(g * p0 / rho0)
    a = a0 + 0.5 * (g - 1.0) * u
    return rho0 * (a / a0) ** (2.0 / (g - 1.0)), u, p0 * (a / a0) ** (2.0 * g / (g - 1.0))


def simple_wave_exact(x, t, u_init, rho0, p0, g):
    """Exact right-running simple wave at time t (before it breaks):
    u(x, t) = u_init(x - (a0 + (gamma + 1)/2 u) t), solved point by point."""
    a0 = np.sqrt(g * p0 / rho0)
    u = u_init(x - a0 * t)
    for _ in range(500):
        u_new = u_init(x - (a0 + 0.5 * (g + 1.0) * u) * t)
        if np.max(np.abs(u_new - u)) < 1e-14:
            u = u_new
            break
        u = u_new
    return simple_wave_state(u, rho0, p0, g)


# ---------------------------------------------------------------- vehicle, steady
def vehicle_steady(g, R, p0, T0, sp, A_far, A_local):
    """Frictionless steady flow past a vehicle moving at speed sp through air
    at rest (p0, T0), seen from the vehicle: isentropic nozzle flow whose
    inflow Mach number is sp / a0 at the full tunnel area A_far.  Returns
    rho, u (in the tunnel frame), p where the free area is A_local
    (Rudolf 1998, section 6.6)."""
    a0 = np.sqrt(g * R * T0)
    M1 = sp / a0
    k = (g + 1.0) / (2.0 * (g - 1.0))

    def mf(M):
        return M * (1.0 + 0.5 * (g - 1.0) * M * M) ** (-k)

    target = A_far * mf(M1) / np.asarray(A_local, dtype=float)
    if np.any(target > mf(1.0)):
        raise ValueError("the flow past the vehicle is choked: no subsonic solution")
    lo, hi = np.zeros_like(target), np.ones_like(target)
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        low = mf(mid) < target
        lo, hi = np.where(low, mid, lo), np.where(low, hi, mid)
    M = 0.5 * (lo + hi)
    tt = 1.0 + 0.5 * (g - 1.0) * M1 * M1
    tl = 1.0 + 0.5 * (g - 1.0) * M * M
    T = T0 * tt / tl
    p = p0 * (tt / tl) ** (g / (g - 1.0))
    return p / (R * T), sp - M * np.sqrt(g * R * T), p


# ---------------------------------------------------------------- vehicle, choked
def _mf(M, g):
    """Mass-flow function M (1 + (g-1)/2 M^2)^(-(g+1)/(2(g-1))): for given
    total conditions the mass flow per unit area is proportional to it."""
    return M * (1.0 + 0.5 * (g - 1.0) * M * M) ** (-(g + 1.0) / (2.0 * (g - 1.0)))


def mach_from_area(ratio, g, supersonic=False):
    """Mach number at which A / A* = ratio (>= 1), subsonic or supersonic root."""
    ratio = np.asarray(ratio, dtype=float)
    target = _mf(1.0, g) / ratio
    lo = np.ones_like(ratio) if supersonic else np.zeros_like(ratio)
    hi = np.full_like(ratio, 50.0) if supersonic else np.ones_like(ratio)
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        below = (_mf(mid, g) > target) if supersonic else (_mf(mid, g) < target)
        lo, hi = np.where(below, mid, lo), np.where(below, hi, mid)
    return 0.5 * (lo + hi)


def critical_mach(sigma, g):
    """Largest vehicle Mach number (speed over the sound speed of the air at
    rest) for which the flow past the vehicle is not choked, when the free
    area alongside the body is sigma times the tunnel area: the subsonic root
    of the area-Mach relation A / A* = 1 / sigma."""
    return float(mach_from_area(1.0 / sigma, g))


def _shock_total_pressure_ratio(M, g):
    """p02 / p01 across a normal shock at Mach number M >= 1."""
    a = ((g + 1.0) * M * M / ((g - 1.0) * M * M + 2.0)) ** (g / (g - 1.0))
    b = ((g + 1.0) / (2.0 * g * M * M - (g - 1.0))) ** (1.0 / (g - 1.0))
    return a * b


def _bisect(f, lo, hi, n=200):
    flo = f(lo)
    for _ in range(n):
        mid = 0.5 * (lo + hi)
        fm = f(mid)
        if (fm > 0.0) == (flo > 0.0):
            lo, flo = mid, fm
        else:
            hi = mid
    return 0.5 * (lo + hi)


def vehicle_choked(g, R, p0, T0, sp, A_t, A_b):
    """Long-time flow around a vehicle that moves at constant speed sp along
    an endless frictionless tunnel (area A_t, free area alongside the body
    A_b) filled with air at rest (p0, T0).

    Below the critical speed the far field is undisturbed and the flow past
    the vehicle is isentropic (see vehicle_steady).  Above it the flow past
    the vehicle is choked and, seen from the vehicle, steady:

      0   air at rest ahead
      |   shock running ahead of the vehicle (shock Mach number Ms)
      1   uniform air pushed ahead of the nose; it enters the nose at the
          critical Mach number M_K of the area ratio A_b / A_t
      -   isentropic nose contraction, sonic flow alongside the body,
          supersonic expansion in the tail up to a normal shock where the
          free area is A_s, subsonic diffusion to the full area
      2   uniform air behind the tail (it has passed the tail shock)
      |   contact surface moving with the air at u2
      2'  air that has not met the vehicle, at the same p2 and u2
      |   rarefaction running backwards into
      0   air at rest behind

    Unknowns and equations: Ms from (sp - u1) / a1 = M_K with the shock
    relations; p2 from mass and total enthalpy (vehicle frame) between 1 and 2
    together with the rarefaction relation u2(p2).  The total-pressure ratio
    p02 / p01 then gives the strength and the place of the tail shock.

    Returns a dict; all velocities are in the tunnel frame.  `regime` is
    "subcritical", "choked" (tail shock on the tail) or "choked-detached"
    (the tail cannot hold the shock: not solved here, state 2 is then nan).
    """
    rho0 = p0 / (R * T0)
    a0 = np.sqrt(g * R * T0)
    sigma = A_b / A_t
    MK = critical_mach(sigma, g)
    out = dict(M_K=MK, a0=a0, rho0=rho0, sp_crit=MK * a0, sigma=sigma)
    if sp / a0 <= MK:
        out.update(regime="subcritical", Ms=1.0, p1=p0, rho1=rho0, u1=0.0, M1=sp / a0,
                   p2=p0, rho2=rho0, u2=0.0, M2=sp / a0, p01=None)
        return out

    def state1(Ms):
        p1 = p0 * (1.0 + 2.0 * g / (g + 1.0) * (Ms * Ms - 1.0))
        rho1 = rho0 * (g + 1.0) * Ms * Ms / ((g - 1.0) * Ms * Ms + 2.0)
        u1 = 2.0 * a0 / (g + 1.0) * (Ms - 1.0 / Ms)
        return p1, rho1, u1, np.sqrt(g * p1 / rho1)

    def f1(Ms):
        p1, rho1, u1, a1 = state1(Ms)
        return (sp - u1) / a1 - MK

    Ms = _bisect(f1, 1.0, 10.0)
    p1, rho1, u1, a1 = state1(Ms)
    w1 = sp - u1
    m = rho1 * w1                                   # mass flow per tunnel area
    H = g / (g - 1.0) * p1 / rho1 + 0.5 * w1 * w1   # total enthalpy, vehicle frame
    tt = 1.0 + 0.5 * (g - 1.0) * MK * MK
    T1 = p1 / (rho1 * R)
    p01, T01 = p1 * tt ** (g / (g - 1.0)), T1 * tt

    def behind(p2):
        if p2 <= p0:                                # rarefaction running backwards
            u2 = 2.0 * a0 / (g - 1.0) * (1.0 - (p2 / p0) ** ((g - 1.0) / (2.0 * g)))
        else:                                       # (shock running backwards)
            u2 = -(p2 - p0) * np.sqrt(2.0 / ((g + 1.0) * rho0)
                                      / (p2 + (g - 1.0) / (g + 1.0) * p0))
        w2 = sp - u2
        rho2 = m / w2
        return u2, w2, rho2

    def f2(p2):
        u2, w2, rho2 = behind(p2)
        return g / (g - 1.0) * p2 / rho2 + 0.5 * w2 * w2 - H

    # the energy residual rises with p2 on the subsonic branch; look for the
    # root with subsonic flow relative to the vehicle, from high pressure down
    grid = np.linspace(2.0 * p1, 1e-3 * p0, 4000)
    vals = np.array([f2(q) for q in grid])
    p2 = np.nan
    for i in range(len(grid) - 1):
        if (vals[i] > 0.0) != (vals[i + 1] > 0.0):
            cand = _bisect(f2, grid[i + 1], grid[i])
            u2, w2, rho2 = behind(cand)
            if w2 / np.sqrt(g * cand / rho2) < 1.0:
                p2 = cand
                break
    if not np.isfinite(p2):
        out.update(regime="choked-detached", Ms=Ms, p1=p1, rho1=rho1, u1=u1, M1=MK,
                   p2=np.nan, rho2=np.nan, u2=np.nan, M2=np.nan, p01=p01, T01=T01)
        return out
    u2, w2, rho2 = behind(p2)
    M2 = w2 / np.sqrt(g * p2 / rho2)
    p02 = p2 * (1.0 + 0.5 * (g - 1.0) * M2 * M2) ** (g / (g - 1.0))
    ratio = p02 / p01
    M_exit = float(mach_from_area(1.0 / sigma, g, supersonic=True))
    ratio_min = _shock_total_pressure_ratio(M_exit, g)
    regime = "choked" if ratio >= ratio_min else "choked-detached"
    Mshock = _bisect(lambda M: _shock_total_pressure_ratio(M, g) - ratio, 1.0, 50.0)
    A_s = A_b * _mf(1.0, g) / _mf(Mshock, g)        # free area where the shock stands
    a2c = a0 * (p2 / p0) ** ((g - 1.0) / (2.0 * g))
    out.update(regime=regime, Ms=Ms, p1=p1, rho1=rho1, u1=u1, M1=MK, T1=T1,
               p2=p2, rho2=rho2, u2=u2, M2=M2, rho2c=g * p2 / a2c ** 2,
               p01=p01, T01=T01, p02=p02, ratio=ratio, ratio_min=ratio_min,
               M_shock=Mshock, A_shock=A_s, M_exit_supersonic=M_exit,
               shock_speed=Ms * a0, mass_flow=m * A_t)
    return out


def vehicle_choked_profile(sol, g, R, sp, A_b, A_local, in_tail):
    """rho, u (tunnel frame), p and the Mach number relative to the vehicle
    along the vehicle for the choked solution `sol` of vehicle_choked.
    A_local: free area at each point; in_tail: True where the point lies
    behind the body (tail ramp and beyond)."""
    A_local = np.asarray(A_local, dtype=float)
    in_tail = np.asarray(in_tail, dtype=bool)
    p01, T01, p02 = sol["p01"], sol["T01"], sol["p02"]
    A_s = sol["A_shock"]
    r1 = np.maximum(A_local / A_b, 1.0)
    M = mach_from_area(r1, g)                       # nose side: subsonic
    pt = np.full(A_local.shape, p01)
    sup = in_tail & (A_local <= A_s)                # tail, before the shock
    M = np.where(sup, mach_from_area(r1, g, supersonic=True), M)
    aft = in_tail & (A_local > A_s)                 # tail, behind the shock
    Astar2 = A_b * p01 / p02
    M = np.where(aft, mach_from_area(np.maximum(A_local / Astar2, 1.0), g), M)
    pt = np.where(aft, p02, pt)
    tl = 1.0 + 0.5 * (g - 1.0) * M * M
    T = T01 / tl
    p = pt * tl ** (-g / (g - 1.0))
    return p / (R * T), sp - M * np.sqrt(g * R * T), p, M
