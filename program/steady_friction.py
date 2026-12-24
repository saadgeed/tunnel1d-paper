"""Steady flow past the vehicle WITH friction: the choking limit of Appendix C.

In the frame of the vehicle the flow past it is steady (or nearly so).  With the
relative speed w = V - u (positive towards the rear) and s measured from the nose
tip rearwards, the model of `tunnel1d/model.py` becomes

    d(rho w A)            = 0
    rho w dw + dp         = -F ds                 F = (f_t + f_v) / A
    d(h + w^2 / 2)        = q ds                  q = -f_t V / (rho w A)

with the friction forces per unit length of the model,

    f_t = -sign(u) Cf_t rho u^2 / 2  P_t          tunnel wall, u = V - w
    f_v =          Cf_v rho w^2 / 2  P_v(s)       vehicle wall

(both positive in the direction of travel).  The tunnel wall moves in this frame
and does work on the air, which is the term q.  Eliminating dp and drho gives

    dw = w [ (g - 1) q ds + g F ds / rho - a^2 dA / A ] / (a^2 - w^2) .

The script integrates this from the nose tip to the rear end of the body and
finds, by bisection, the Mach number of the arriving flow at which the flow
becomes sonic there.  Without friction it returns the critical Mach number of
the area-Mach relation (0.3328), which is its check.

    python steady_friction.py
"""
import math

import numpy as np

import paperlib as P

G, R = P.G, P.R
AT, AV, PT, PV, LN, LV = 19.5, 9.0, 19.0, 10.5, 20.0, 200.0   # the case table of the paper (Table 2)
CFT, CFV = 0.005, 0.003


def march(V, p1, rho1, u1, cft=CFT, cfv=CFV, n=20000):
    """Integrate from the nose tip to the rear end of the body.

    Returns (s_sonic, Mach): s_sonic is None when the flow stays subsonic, and
    Mach is then the Mach number at the rear end of the body."""
    w = V - u1
    mdot = rho1 * w * AT
    s, ds = 0.0, (LV - LN) / n
    p, rho = p1, rho1
    for _ in range(n):
        r = s / LN
        if r < 1.0:                                   # nose: s(r) = 3 r^2 - 2 r^3
            a_v = AV * (3 * r * r - 2 * r ** 3)
            da_v = AV * (6 * r - 6 * r * r) / LN
        else:
            a_v, da_v = AV, 0.0
        A, dA = AT - a_v, -da_v * ds
        a2 = G * p / rho
        if w * w >= 0.9999 * a2:
            return s, 1.0
        u = V - w
        f_t = -math.copysign(1.0, u) * cft * 0.5 * rho * u * u * PT
        f_v = cfv * 0.5 * rho * w * w * PV * math.sqrt(a_v / AV)
        F = (f_t + f_v) / A
        q = -f_t * V / mdot
        dw = w * ((G - 1) * q * ds + G * F * ds / rho - a2 * dA / A) / (a2 - w * w)
        dp = -F * ds - rho * w * dw
        drho = -rho * (dw / w + dA / A)
        w, p, rho, s = w + dw, p + dp, rho + drho, s + ds
    return None, w / math.sqrt(G * p / rho)


def limit(V, p1, rho1, **kw):
    """Largest Mach number of the arriving flow for which the flow stays subsonic."""
    a1 = math.sqrt(G * p1 / rho1)
    lo, hi = 0.10, 0.34
    for _ in range(30):
        m = 0.5 * (lo + hi)
        s_sonic, _ = march(V, p1, rho1, V - m * a1, **kw)
        lo, hi = (m, hi) if s_sonic is None else (lo, m)
    return lo


def main():
    rho0 = 15000.0 / (R * 288.15)
    V = 380.0 / 3.6
    print("Undisturbed air ahead of the nose, 380 km/h: limit of the arriving Mach number")
    print(f"  no friction        {limit(V, 15000.0, rho0, cft=0.0, cfv=0.0):.4f}   (area-Mach relation: 0.3328)")
    print(f"  vehicle wall only  {limit(V, 15000.0, rho0, cft=0.0):.4f}")
    print(f"  tunnel wall only   {limit(V, 15000.0, rho0, cfv=0.0):.4f}")
    print(f"  both               {limit(V, 15000.0, rho0):.4f}")
    for vk in (320, 380, 420, 460, 500, 600):
        print(f"  both, {vk} km/h     {limit(vk / 3.6, 15000.0, rho0):.4f}")

    print("\nWith the state 20 m ahead of the nose taken from the finite-volume runs (2 m grid):")
    runs = (("fast3_v350_hllc_dx2", "closed tunnel, 350 km/h, end of the run at speed (not choked)"),
            ("fast3_v380_hllc_dx2", "closed tunnel, 380 km/h, at the onset"),
            ("fast3_v420_hllc_dx2", "closed tunnel, 420 km/h, at the onset"),
            ("fast3_v600_hllc_dx2", "closed tunnel, 600 km/h run, at the onset (accelerating)"),
            ("tube_v380_fric_hllc_dx2", "long tunnel, 380 km/h, end of run (not choked)"),
            ("tube_v420_fric_hllc_dx2", "long tunnel, 420 km/h, end of run (not choked)"),
            ("tube_v460_fric_hllc_dx2", "long tunnel, 460 km/h, end of run (not choked)"),
            ("tube_v600_fric_hllc_dx2", "long tunnel, 600 km/h, end of run (choked)"))
    for name, label in runs:
        d = P.load(name)
        if d is None:
            print(f"  {label}: run not found")
            continue
        sonic = np.where(d["mach_rel_max"] >= 1.0)[0]
        if name.startswith("fast3"):
            t_at = d["t"][sonic[0]] if len(sonic) else d["meta"]["t_cruise"][1] - 0.5
        else:
            t_at = d["t"][-1]
        k = int(np.argmin(np.abs(d["win_t"] - t_at)))
        xi = d["win_xi"]
        at = lambda key, where: float(np.interp(where, xi, d[key][k]))
        V = float(np.interp(d["win_t"][k], d["t"], d["speed"]))
        p1, r1, u1 = at("win_p", 220.0), at("win_rho", 220.0), at("win_u", 220.0)
        m_run = (V - u1) / math.sqrt(G * p1 / r1)
        s_sonic, m_rear = march(V, p1, r1, u1)
        m_rear_run = (V - at("win_u", 20.0)) / math.sqrt(G * at("win_p", 20.0) / at("win_rho", 20.0))
        print(f"  {label}\n      V = {V * 3.6:.0f} km/h; arriving Mach number in the run {m_run:.3f}, steady limit "
              f"{limit(V, p1, r1):.3f}; Mach number at the rear end of the body: steady {m_rear:.3f}, run {m_rear_run:.3f}")


if __name__ == "__main__":
    main()
