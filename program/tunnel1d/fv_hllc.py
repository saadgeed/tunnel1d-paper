"""Finite-volume scheme: HLLC flux, MUSCL reconstruction, SSP Runge-Kutta 2.

The stored unknowns are the amounts in each cell, Q_i = (mass, momentum, total
energy) of the air in cell i.  With F the HLLC flux per unit area at a face
and Sf(t) the free area of that face:

    dQ_i/dt = -(F Sf)_{i+1/2} + (F Sf)_{i-1/2}
              + [0, p_i (Sf_{i+1/2} - Sf_{i-1/2}), p_i sp (Sf_{i+1/2} - Sf_{i-1/2})]
              + [0, S_m, S_E]_i dx

The second line is the pressure of the vehicle wall on the air (p dA/dx) and
the work of that wall (-p dA/dt = sp p dA/dx for a rigid vehicle).  Mass has
no source: the sum of the cell masses changes only by what crosses the two
ends, to round-off.
"""
from __future__ import annotations

import numpy as np

from .model import Case


def hllc_flux(WL, WR, g):
    """HLLC flux per unit area from left / right states (rho, u, p), with the
    pressure-based wave-speed estimate (PVRS) of Toro."""
    rL, uL, pL = WL
    rR, uR, pR = WR
    aL = np.sqrt(g * pL / rL)
    aR = np.sqrt(g * pR / rR)
    ps = np.maximum(0.0, 0.5 * (pL + pR) - 0.125 * (uR - uL) * (rL + rR) * (aL + aR))
    k = (g + 1.0) / (2.0 * g)
    qL = np.where(ps > pL, np.sqrt(1.0 + k * (ps / pL - 1.0)), 1.0)
    qR = np.where(ps > pR, np.sqrt(1.0 + k * (ps / pR - 1.0)), 1.0)
    SL = uL - aL * qL
    SR = uR + aR * qR
    SM = (pR - pL + rL * uL * (SL - uL) - rR * uR * (SR - uR)) / (
        rL * (SL - uL) - rR * (SR - uR))

    EL = pL / (g - 1.0) + 0.5 * rL * uL * uL
    ER = pR / (g - 1.0) + 0.5 * rR * uR * uR
    FL = np.array([rL * uL, rL * uL * uL + pL, uL * (EL + pL)])
    FR = np.array([rR * uR, rR * uR * uR + pR, uR * (ER + pR)])
    UL = np.array([rL, rL * uL, EL])
    UR = np.array([rR, rR * uR, ER])

    cL = rL * (SL - uL) / (SL - SM)
    cR = rR * (SR - uR) / (SR - SM)
    UsL = np.array([cL, cL * SM,
                    cL * (EL / rL + (SM - uL) * (SM + pL / (rL * (SL - uL))))])
    UsR = np.array([cR, cR * SM,
                    cR * (ER / rR + (SM - uR) * (SM + pR / (rR * (SR - uR))))])

    F = np.where(SL >= 0.0, FL,
                 np.where(SM >= 0.0, FL + SL * (UsL - UL),
                          np.where(SR > 0.0, FR + SR * (UsR - UR), FR)))
    return F


def _van_leer(dl, dr):
    prod = dl * dr
    with np.errstate(divide="ignore", invalid="ignore"):
        s = np.where(prod > 0.0, 2.0 * prod / (dl + dr), 0.0)
    return s


def _minmod(dl, dr):
    return np.where(dl * dr > 0.0, np.where(np.abs(dl) < np.abs(dr), dl, dr), 0.0)


_LIMITERS = {"vanleer": _van_leer, "minmod": _minmod,
             "none": lambda dl, dr: 0.5 * (dl + dr),
             "first_order": lambda dl, dr: np.zeros_like(dl)}


class FVSolver:
    name = "HLLC"

    def __init__(self, case: Case, nx: int, cfl: float = 0.4, limiter: str = "vanleer"):
        self.case, self.nx, self.cfl = case, int(nx), float(cfl)
        self.g = case.gas.gamma
        self.limit = _LIMITERS[limiter]
        L = case.tunnel.length
        self.dx = L / self.nx
        self.xf = np.linspace(0.0, L, self.nx + 1)          # faces
        self.x = 0.5 * (self.xf[1:] + self.xf[:-1])         # cell centres
        self.t = 0.0
        rho, u, p = case.initial_state(self.x)
        V = self._volumes(0.0)
        self.Q = np.array([rho * V, rho * u * V,
                           (p / (self.g - 1.0) + 0.5 * rho * u * u) * V])
        self.work = 0.0        # energy given to the air by the vehicle so far [J]
        self.steps = 0

    # ---- geometry at time t
    def _volumes(self, t):
        return self.case.free_volume(self.xf[:-1], self.xf[1:], t)

    def _face_areas(self, t):
        return self.case.area(self.xf, t)

    # ---- state
    def _primitive(self, Q, t):
        V = self._volumes(t)
        rho = Q[0] / V
        u = Q[1] / Q[0]
        p = (self.g - 1.0) * (Q[2] / V - 0.5 * rho * u * u)
        return rho, u, p

    @property
    def state(self):
        return self._primitive(self.Q, self.t)

    def max_speed(self):
        rho, u, p = self.state
        return float(np.max(np.abs(u) + np.sqrt(self.g * p / rho)))

    # ---- right-hand side
    def _ghosts(self, W):
        tu = self.case.tunnel
        Wg = np.empty((3, self.nx + 4))
        Wg[:, 2:-2] = W
        for side, kind in (("left", tu.left), ("right", tu.right)):
            if side == "left":
                inner = W[:, [1, 0]]           # mirror image of cells 1, 0
                sl = slice(0, 2)
            else:
                inner = W[:, [-1, -2]]
                sl = slice(self.nx + 2, self.nx + 4)
            if kind == "wall":
                gh = inner.copy()
                gh[1] = -gh[1]
            elif kind == "zero_gradient":
                edge = W[:, [0]] if side == "left" else W[:, [-1]]
                gh = np.repeat(edge, 2, axis=1)
            else:
                raise ValueError(f"unknown end condition {kind!r}")
            Wg[:, sl] = gh
        return Wg

    def _rhs(self, Q, t):
        case, g, nx = self.case, self.g, self.nx
        rho, u, p = self._primitive(Q, t)
        Wg = self._ghosts(np.array([rho, u, p]))
        dl = Wg[:, 1:-1] - Wg[:, :-2]
        dr = Wg[:, 2:] - Wg[:, 1:-1]
        slope = self.limit(dl, dr)                       # cells -1 .. nx
        WL = Wg[:, 1:nx + 2] + 0.5 * slope[:, 0:nx + 1]   # left of face i+1/2
        WR = Wg[:, 2:nx + 3] - 0.5 * slope[:, 1:nx + 2]   # right of it
        F = hllc_flux(WL, WR, g)
        if case.tunnel.left == "wall":
            F[0, 0] = 0.0
            F[2, 0] = 0.0
        if case.tunnel.right == "wall":
            F[0, -1] = 0.0
            F[2, -1] = 0.0

        Sf = self._face_areas(t)
        dS = Sf[1:] - Sf[:-1]
        dQ = -(F[:, 1:] * Sf[1:] - F[:, :-1] * Sf[:-1])
        sp = case.speed(t)
        s_m, s_e = case.friction(self.x, t, rho, u)
        dQ[1] += p * dS + s_m * self.dx
        e_src = p * sp * dS + s_e * self.dx
        dQ[2] += e_src
        return dQ, float(np.sum(e_src))

    # ---- one step of SSP Runge-Kutta 2 (Heun)
    def step(self, dt):
        k1, w1 = self._rhs(self.Q, self.t)
        Q1 = self.Q + dt * k1
        k2, w2 = self._rhs(Q1, self.t + dt)
        self.Q = 0.5 * self.Q + 0.5 * (Q1 + dt * k2)
        self.work += 0.5 * dt * (w1 + w2)
        self.t += dt
        self.steps += 1

    def stable_dt(self):
        return self.cfl * self.dx / self.max_speed()

    # ---- audit and sampling
    def mass(self):
        return float(np.sum(self.Q[0]))

    def energy(self):
        return float(np.sum(self.Q[2]))

    def sample(self, xq):
        rho, u, p = self.state
        return (np.interp(xq, self.x, rho), np.interp(xq, self.x, u),
                np.interp(xq, self.x, p))
