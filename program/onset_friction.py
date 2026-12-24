"""Onset of choking against friction: how far below the frictionless critical
speed a vehicle chokes when the tunnel is rougher or the vehicle longer.

Extends `steady_friction.py` (Appendix C) from one vehicle to a family.  The
steady model along the vehicle is the same one (vehicle frame, friction of the
tunnel wall and of the vehicle wall, work of the moving tunnel wall); it is
integrated here through the tail as well, down to the tail tip.

The speed at which the gap chokes depends on the state of the air arriving at
the nose, and that depends on how much air the vehicle has pushed ahead of it.
Two limits bracket every tunnel:

  early  just after the vehicle reaches its speed in a long tunnel.  The air
         ahead and behind is set in motion by simple waves (compression ahead,
         expansion behind); the speed u1 it is pushed at follows from the
         steady flow past the vehicle: the state at the tail tip must match
         the expansion wave behind.  Friction on the moving air columns is
         left out, so this is the most air pushed ahead and the HIGHEST
         onset speed.
  late   the air ahead is back at rest at its undisturbed state (long time in
         a long tunnel, where the friction of the growing column ahead stops
         it; a closed tunnel after the reflections).  The LOWEST onset speed.

A real tunnel chokes between the two, closer to "late" the longer the vehicle
runs at speed.  Without friction both give the critical speed of the
area-Mach relation (407.6 km/h for the case).

The friction parameter of the figure is

    Phi = (Cf_t P_t + Cf_v P_v) L_v / (A_t - A_v)

(Fanning factors, perimeters, vehicle length, area of the gap); the case of
the paper has Phi = 2.41.  Phi is changed by the vehicle length and by a common
factor on both friction factors; the two routes are compared to see whether Phi
alone sets the onset.

    python onset_friction.py            (about 10 minutes)
"""
import json
import math
from pathlib import Path

G, R = 1.4, 287.0
P0, T0 = 15000.0, 288.15
RHO0 = P0 / (R * T0)
A0 = math.sqrt(G * R * T0)
AT, AV, PT, PV, LN = 19.5, 9.0, 19.0, 10.5, 20.0       # Table 2 of the paper
CFT, CFV, LV = 0.005, 0.003, 200.0
OUT = Path(__file__).resolve().parent.parent / "data" / "tables"
NSTEP = 6000


def phi(lv=LV, cft=CFT, cfv=CFV):
    return (cft * PT + cfv * PV) * lv / (AT - AV)


def area(s, lv):
    """Vehicle area and its slope at s (from the nose tip): smooth ends of LN."""
    if s < LN:
        r = s / LN
        return AV * (3 * r * r - 2 * r ** 3), AV * (6 * r - 6 * r * r) / LN
    if s > lv - LN:
        r = (lv - s) / LN
        return AV * (3 * r * r - 2 * r ** 3), -AV * (6 * r - 6 * r * r) / LN
    return AV, 0.0


def march(V, p1, rho1, u1, lv, cft, cfv, to_tail=False):
    """Steady flow from the nose tip rearwards (model of steady_friction.py).

    Returns (sonic, w, p, rho) at the rear end of the body (to_tail False) or
    at the tail tip (to_tail True); sonic is True when the flow reaches Mach 1
    on the way.  With friction the first sonic point lies a little way into
    the tail, where the widening gap first outweighs the friction (the slope
    of the vehicle ends is zero where they meet the body), so choking is
    tested down to the tail tip here.

    Mass and total enthalpy are carried exactly (rho = mdot / (w A),
    h = H - w^2 / 2), and w and H are stepped with the midpoint rule, so the
    flow without friction comes back to the state ahead at the tail tip."""
    cp = G * R / (G - 1)
    w = V - u1
    mdot = rho1 * w * AT
    H = cp * p1 / (rho1 * R) + 0.5 * w * w
    s_end = lv if to_tail else lv - LN
    ds = s_end / NSTEP

    def rates(s, w, H):
        a_v, da_v = area(s, lv)
        A = AT - a_v
        rho = mdot / (w * A)
        p = rho * R * (H - 0.5 * w * w) / cp
        a2 = G * p / rho
        if w * w >= 0.9999 * a2:
            return None
        u = V - w
        f_t = -math.copysign(1.0, u) * cft * 0.5 * rho * u * u * PT
        f_v = cfv * 0.5 * rho * w * w * PV * math.sqrt(max(a_v, 0.0) / AV)
        F = (f_t + f_v) / A
        q = -f_t * V / mdot
        dw = w * ((G - 1) * q + G * F / rho + a2 * da_v / A) / (a2 - w * w)
        return dw, q

    s = 0.0
    for _ in range(NSTEP):
        k1 = rates(s, w, H)
        if k1 is None:
            return True, w, None, None
        k2 = rates(s + 0.5 * ds, w + 0.5 * ds * k1[0], H + 0.5 * ds * k1[1])
        if k2 is None:
            return True, w, None, None
        w, H, s = w + ds * k2[0], H + ds * k2[1], s + ds
    a_v, _ = area(s, lv)
    rho = mdot / (w * (AT - a_v))
    p = rho * R * (H - 0.5 * w * w) / cp
    if w * w >= 0.9999 * G * p / rho:
        return True, w, p, rho
    return False, w, p, rho


def ahead(u1):
    """State ahead of the nose behind a simple compression wave, air moving at u1."""
    a1 = A0 + 0.5 * (G - 1) * u1
    p1 = P0 * (a1 / A0) ** (2 * G / (G - 1))
    return p1, G * p1 / a1 ** 2


def behind_p(u2):
    """Pressure behind a simple expansion wave running back into still air, air moving at u2."""
    return P0 * (1.0 - 0.5 * (G - 1) * u2 / A0) ** (2 * G / (G - 1))


def mismatch(V, u1, lv, cft, cfv):
    """Tail-tip pressure minus the pressure the expansion wave behind allows."""
    sonic, w2, p2, _ = march(V, *ahead(u1), u1, lv, cft, cfv, to_tail=True)
    return None if sonic else p2 - behind_p(V - w2)


def choked_early(V, lv, cft, cfv, delta=2.5e-4):
    """True if the vehicle at V chokes with the air pushed ahead (early limit).

    The consistent u1 makes the tail-tip pressure match the expansion wave
    behind; the mismatch rises with u1, so the flow is choked if the mismatch
    is already positive at the smallest u1 that keeps the flow subsonic."""
    if not march(V, *ahead(0.0), 0.0, lv, cft, cfv, to_tail=True)[0]:
        return mismatch(V, 0.0, lv, cft, cfv) > 1e-4 * P0      # 1.5 Pa
    lo, hi = 0.0, V
    for _ in range(34):
        m = 0.5 * (lo + hi)
        lo, hi = (m, hi) if march(V, *ahead(m), m, lv, cft, cfv, to_tail=True)[0] else (lo, m)
    # AT the limit the flow passes Mach 1 inside the tail and the step across
    # that point is unreliable; just above it the mismatch goes as a + b sqrt(du).
    # Two offsets, du and du/4, give the value at the limit: a = 2 m(du/4) - m(du).
    m1 = mismatch(V, hi + delta * V, lv, cft, cfv)
    m2 = mismatch(V, hi + 0.25 * delta * V, lv, cft, cfv)
    return 2.0 * m2 - m1 > 0.0


def pushed(V, lv=LV, cft=CFT, cfv=CFV):
    """Early limit below the onset: the speed u1 the air ahead is pushed at and
    the Mach number of the arriving flow, (V - u1) / a1."""
    lo, hi = 0.0, V
    for _ in range(30):
        m = 0.5 * (lo + hi)
        sonic, w2, p2, _ = march(V, *ahead(m), m, lv, cft, cfv, to_tail=True)
        lo, hi = (m, hi) if sonic or p2 - behind_p(V - w2) < 0.0 else (lo, m)
    a1 = A0 + 0.5 * (G - 1) * hi
    return hi, (V - hi) / a1


def onset_early(lv, cft, cfv):
    lo, hi = 150.0 / 3.6, 800.0 / 3.6
    for _ in range(22):
        m = 0.5 * (lo + hi)
        lo, hi = (lo, m) if choked_early(m, lv, cft, cfv) else (m, hi)
    return 0.5 * (lo + hi)


def onset_late(lv, cft, cfv):
    """Air ahead at rest and undisturbed: the gap chokes where V itself reaches the limit."""
    lo, hi = 150.0 / 3.6, 420.0 / 3.6
    for _ in range(22):
        m = 0.5 * (lo + hi)
        lo, hi = (lo, m) if march(m, P0, RHO0, 0.0, lv, cft, cfv, to_tail=True)[0] else (m, hi)
    return 0.5 * (lo + hi)


def main():
    rows = []
    def run(route, lv, c):
        cft, cfv = CFT * c, CFV * c
        ve, vl = onset_early(lv, cft, cfv) * 3.6, onset_late(lv, cft, cfv) * 3.6
        r = dict(route=route, L_v=lv, Cf_scale=c, Cf_t=cft, Cf_v=cfv, phi=phi(lv, cft, cfv),
                 onset_early_kmh=ve, onset_late_kmh=vl)
        rows.append(r)
        print(f"  {route:7s} L = {lv:5.0f} m  Cf x {c:4.2f}  Phi = {r['phi']:5.2f}   "
              f"early {ve:6.1f} km/h   late {vl:6.1f} km/h", flush=True)

    print("Early limit, case of the paper: air pushed ahead and Mach number of the arriving flow")
    check = []
    for vk in (320, 380, 420, 460):
        u1, m1 = pushed(vk / 3.6)
        check.append(dict(V_kmh=vk, u1=u1, mach_arriving=m1))
        print(f"  {vk} km/h: u1 = {u1:5.1f} m/s, arriving Mach number {m1:.3f}", flush=True)
    print("Onset of choking (frictionless critical speed 407.6 km/h)")
    for c in (0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0):
        run("factor", LV, c)
    for lv in (100.0, 300.0, 400.0, 600.0, 800.0):
        run("length", lv, 1.0)
    # the split between the walls: tunnel wall only / vehicle wall only, case values
    for route, (ct, cv) in (("tunnel", (CFT, 0.0)), ("vehicle", (0.0, CFV))):
        ve = onset_early(LV, ct, cv) * 3.6
        vl = onset_late(LV, ct, cv) * 3.6
        rows.append(dict(route=route, L_v=LV, Cf_scale=1.0, Cf_t=ct, Cf_v=cv, phi=phi(LV, ct, cv),
                         onset_early_kmh=ve, onset_late_kmh=vl))
        print(f"  {route:7s} wall only, case values, Phi = {phi(LV, ct, cv):5.2f}   "
              f"early {ve:6.1f} km/h   late {vl:6.1f} km/h", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "onset_friction.json").write_text(json.dumps(dict(onset=rows, early_state=check), indent=1))


if __name__ == "__main__":
    main()
