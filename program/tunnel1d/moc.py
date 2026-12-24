"""Method of characteristics on a fixed grid (non-homentropic).

The unknowns are p, u and rho at the grid nodes.  The same equations as in
model.py, written along the three characteristic directions:

    along dx/dt = u + a :   dp + rho a du = (G + rho a f) dt
    along dx/dt = u - a :   dp - rho a du = (G - rho a f) dt
    along dx/dt = u     :   dp - a^2 drho = H dt

    f = S_m / (rho A)                              friction force per unit mass
    H = (gamma - 1) (S_E - u S_m) / A              heating of the air
    G = -(rho a^2 / A) (dA/dt + u dA/dx) + H       area change + heating

with dA/dt + u dA/dx = (u - sp) dA/dx for a rigid vehicle moving at speed sp.

Each step, for every node P at the new time: the three characteristics are
traced back to the old time level, the old solution is interpolated at their
feet, and the three relations are solved for p, u, rho at P.  The speeds and
the right-hand sides are averaged between foot and P (trapezoidal rule) and
the step is iterated, which makes the time integration second order.

interp = "linear" is the classical scheme; "cubic" uses four-point Lagrange
interpolation at the feet; "cubic-limited" is the cubic value kept within the
two grid values that bracket the foot (no new extremum can be created).
"""
from __future__ import annotations

import numpy as np

from .model import Case

# three-point Gauss-Legendre rule on [0, 1], for the audit integrals
_GP = 0.5 + 0.5 * np.array([-np.sqrt(0.6), 0.0, np.sqrt(0.6)])
_GW = 0.5 * np.array([5.0 / 9.0, 8.0 / 9.0, 5.0 / 9.0])


class MoCSolver:
    name = "MoC"

    def __init__(self, case: Case, nx: int, courant: float = 0.9,
                 interp: str = "linear", n_iter: int = 3):
        self.case, self.nx, self.cfl = case, int(nx), float(courant)
        self.interp, self.n_iter = interp, int(n_iter)
        self.g = case.gas.gamma
        L = case.tunnel.length
        self.dx = L / self.nx
        self.x = np.linspace(0.0, L, self.nx + 1)            # nodes
        self.t = 0.0
        self.rho, self.u, self.p = (np.array(v, dtype=float)
                                    for v in case.initial_state(self.x))
        self.work = 0.0
        self.steps = 0
        self._power_old = self._power()

    # ---- helpers
    @property
    def state(self):
        return self.rho, self.u, self.p

    def max_speed(self):
        return float(np.max(np.abs(self.u) + np.sqrt(self.g * self.p / self.rho)))

    def stable_dt(self):
        return self.cfl * self.dx / self.max_speed()

    def _at(self, xq):
        """Old-level (rho, u, p) interpolated at the points xq."""
        s = xq / self.dx
        j = np.clip(np.floor(s).astype(int), 0, self.nx - 1)
        w = s - j
        out = []
        cubic = self.interp in ("cubic", "cubic-limited")
        limited = self.interp == "cubic-limited"
        if cubic:
            inner = (j >= 1) & (j <= self.nx - 2)
            jm, jp = np.clip(j - 1, 0, self.nx), np.clip(j + 2, 0, self.nx)
            c0 = -w * (w - 1.0) * (w - 2.0) / 6.0
            c1 = (w + 1.0) * (w - 1.0) * (w - 2.0) / 2.0
            c2 = -(w + 1.0) * w * (w - 2.0) / 2.0
            c3 = (w + 1.0) * w * (w - 1.0) / 6.0
        for v in (self.rho, self.u, self.p):
            lin = (1.0 - w) * v[j] + w * v[j + 1]
            if cubic:
                cub = c0 * v[jm] + c1 * v[j] + c2 * v[j + 1] + c3 * v[jp]
                if limited:
                    cub = np.clip(cub, np.minimum(v[j], v[j + 1]), np.maximum(v[j], v[j + 1]))
                lin = np.where(inner, cub, lin)
            out.append(lin)
        return out

    def _terms(self, x, t, rho, u, p):
        """G, rho*a*f and H of the characteristic relations at (x, t)."""
        case, g = self.case, self.g
        A = case.area(x, t)
        s_m, s_e = case.friction(x, t, rho, u)
        a2 = g * p / rho
        H = (g - 1.0) * (s_e - u * s_m) / A
        G = -(rho * a2 / A) * (u - case.speed(t)) * case.dAdx(x, t) + H
        raf = np.sqrt(a2) * s_m / A
        return G, raf, H

    # ---- one step
    def step(self, dt):
        g, x = self.g, self.x
        t0, t1 = self.t, self.t + dt
        r0, u0, p0 = self.rho, self.u, self.p
        a0 = np.sqrt(g * p0 / r0)
        rP, uP, pP = r0.copy(), u0.copy(), p0.copy()
        aP = a0
        xp, xm, xc = x - (u0 + a0) * dt, x - (u0 - a0) * dt, x - u0 * dt
        left, right = self.case.tunnel.left, self.case.tunnel.right

        for _ in range(self.n_iter):
            rp, up, pp = self._at(xp)
            rm, um, pm = self._at(xm)
            rc, uc, pc = self._at(xc)
            ap, am = np.sqrt(g * pp / rp), np.sqrt(g * pm / rm)
            Gp, Fp, _ = self._terms(xp, t0, rp, up, pp)
            Gm, Fm, _ = self._terms(xm, t0, rm, um, pm)
            _, _, Hc = self._terms(xc, t0, rc, uc, pc)
            GP, FP, HP = self._terms(x, t1, rP, uP, pP)

            Zp = 0.5 * (rp * ap + rP * aP)
            Zm = 0.5 * (rm * am + rP * aP)
            Rp = pp + Zp * up + 0.5 * dt * ((Gp + Fp) + (GP + FP))
            Rm = pm - Zm * um + 0.5 * dt * ((Gm - Fm) + (GP - FP))
            uN = (Rp - Rm) / (Zp + Zm)
            pN = (Zm * Rp + Zp * Rm) / (Zp + Zm)
            if left == "wall":
                uN[0], pN[0] = 0.0, Rm[0]
            if right == "wall":
                uN[-1], pN[-1] = 0.0, Rp[-1]
            c2 = 0.5 * (g * pc / rc + aP * aP)
            rN = rc + (pN - pc - 0.5 * dt * (Hc + HP)) / c2
            if left == "zero_gradient":
                rN[0], uN[0], pN[0] = rN[1], uN[1], pN[1]
            if right == "zero_gradient":
                rN[-1], uN[-1], pN[-1] = rN[-2], uN[-2], pN[-2]

            rP, uP, pP = rN, uN, pN
            aP = np.sqrt(g * pP / rP)
            xp = x - 0.5 * ((up + ap) + (uP + aP)) * dt
            xm = x - 0.5 * ((um - am) + (uP - aP)) * dt
            xc = x - 0.5 * (uc + uP) * dt

        self.rho, self.u, self.p = rP, uP, pP
        self.t = t1
        self.steps += 1
        power_new = self._power()
        self.work += 0.5 * dt * (self._power_old + power_new)
        self._power_old = power_new

    # ---- audit: integrals of the node values (linear between nodes) with the
    #      exact area, by three-point Gauss quadrature in every interval
    def _gauss(self):
        xg = self.x[:-1][None, :] + _GP[:, None] * self.dx
        w = _GP[:, None]
        r = (1.0 - w) * self.rho[:-1] + w * self.rho[1:]
        u = (1.0 - w) * self.u[:-1] + w * self.u[1:]
        p = (1.0 - w) * self.p[:-1] + w * self.p[1:]
        return xg, r, u, p

    def _sum(self, f):
        return float(np.sum(_GW[:, None] * f) * self.dx)

    def mass(self):
        xg, r, u, p = self._gauss()
        return self._sum(r * self.case.area(xg, self.t))

    def energy(self):
        xg, r, u, p = self._gauss()
        return self._sum((p / (self.g - 1.0) + 0.5 * r * u * u)
                         * self.case.area(xg, self.t))

    def _power(self):
        """Power given to the air by the vehicle: sp * (wall pressure + friction)."""
        case = self.case
        if case.vehicle is None:
            return 0.0
        xg, r, u, p = self._gauss()
        _, s_e = case.friction(xg, self.t, r, u)
        return self._sum(case.speed(self.t) * p * case.dAdx(xg, self.t) + s_e)

    def sample(self, xq):
        return (np.interp(xq, self.x, self.rho), np.interp(xq, self.x, self.u),
                np.interp(xq, self.x, self.p))
