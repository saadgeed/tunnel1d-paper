"""The shared physical model: gas, tunnel, vehicle, vehicle motion, friction.

Both numerical schemes (fv_hllc.py and moc.py) take ALL of their physics from
this file and from nothing else.  A scheme only decides how the governing
equations are discretised; it never has its own copy of a physical law.

Governing equations (quasi-one-dimensional flow of a perfect gas in a duct
whose free cross-section A(x, t) changes because a vehicle moves through it):

    d(rho A)/dt   + d(rho u A)/dx          = 0
    d(rho u A)/dt + d((rho u^2 + p) A)/dx  = p dA/dx + S_m
    d(rho E A)/dt + d((rho E + p) u A)/dx  = -p dA/dt + S_E

    A(x, t) = A_tunnel - A_vehicle(x - x_tail(t))
    E       = p / ((gamma - 1) rho) + u^2 / 2

S_m [N/m] and S_E [W/m] are the friction sources of `Case.friction`:

    tunnel wall :  f_tu = -sgn(u) Cf_tu (rho/2) u^2 P_tu        (no work)
    vehicle wall:  f_v  = -sgn(v) Cf_v  (rho/2) v^2 P_v ,  v = u - sp
    S_m = f_tu + f_v ,   S_E = sp * f_v

with sp the vehicle speed.  These are the forms of Rudolf (1998), eqs. 5.5,
5.7 and 5.8; Cf is the skin-friction (Fanning) coefficient.  The walls are
adiabatic: the heat made by friction stays in the air.
"""
from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np


# ---------------------------------------------------------------- gas
@dataclass(frozen=True)
class Gas:
    gamma: float = 1.4
    R: float = 287.0

    def density(self, p, T):
        return p / (self.R * T)

    def sound_speed(self, rho, p):
        return np.sqrt(self.gamma * p / rho)


# ---------------------------------------------------------------- vehicle shape
def _s(r):
    """Smooth step 3r^2 - 2r^3 on [0, 1] (0 below, 1 above)."""
    r = np.clip(r, 0.0, 1.0)
    return r * r * (3.0 - 2.0 * r)


def _ds(r):
    """Derivative of the smooth step (0 outside [0, 1])."""
    r = np.clip(r, 0.0, 1.0)
    return 6.0 * r * (1.0 - r)


def _is(r):
    """Integral of the smooth step from 0 to r (r clipped to [0, 1])."""
    r = np.clip(r, 0.0, 1.0)
    return r ** 3 - 0.5 * r ** 4


@dataclass(frozen=True)
class Vehicle:
    """A vehicle as a cross-section profile A_v(xi), xi measured from the tail
    tip towards the nose tip.  Tail and nose are smooth-step ramps with
    horizontal tangents at both ends (Rudolf 1998, eq. 6.46)."""
    length: float        # tip to tip [m]
    area: float          # largest cross-section [m2]
    perimeter: float     # largest perimeter [m]
    nose_len: float      # length of the nose ramp [m]
    tail_len: float      # length of the tail ramp [m]
    cf: float = 0.0      # skin-friction coefficient of the vehicle wall

    def area_at(self, xi):
        xi = np.asarray(xi, dtype=float)
        up = _s(xi / self.tail_len)
        down = _s((self.length - xi) / self.nose_len)
        return self.area * np.minimum(up, down)

    def darea_at(self, xi):
        """dA_v/dxi."""
        xi = np.asarray(xi, dtype=float)
        rise = _ds(xi / self.tail_len) / self.tail_len
        fall = _ds((self.length - xi) / self.nose_len) / self.nose_len
        return self.area * (rise - fall)

    def volume_upto(self, xi):
        """Integral of A_v from minus infinity to xi (exact)."""
        xi = np.asarray(xi, dtype=float)
        lt, ln, L = self.tail_len, self.nose_len, self.length
        body = np.clip(xi - lt, 0.0, L - ln - lt)
        return self.area * (lt * _is(xi / lt) + body
                            + ln * (0.5 - _is((L - xi) / ln)))

    def perimeter_at(self, xi):
        """Perimeter scaled with the square root of the local area (the nose
        and the tail are taken as geometrically similar to the body)."""
        return self.perimeter * np.sqrt(self.area_at(xi) / self.area)


# ---------------------------------------------------------------- vehicle motion
class Motion:
    """Position and speed of the tail tip: pieces of constant acceleration,
    then constant speed for ever.  segments = [(duration, acceleration), ...]"""

    def __init__(self, x0: float, segments=(), v0: float = 0.0):
        self.t, self.x, self.v, self.acc = [0.0], [float(x0)], [float(v0)], []
        for dur, a in segments:
            self.acc.append(float(a))
            self.x.append(self.x[-1] + self.v[-1] * dur + 0.5 * a * dur * dur)
            self.v.append(self.v[-1] + a * dur)
            self.t.append(self.t[-1] + dur)
        self.acc.append(0.0)

    def _k(self, t: float) -> int:
        return min(max(bisect_right(self.t, t) - 1, 0), len(self.acc) - 1)

    def speed(self, t: float) -> float:
        k = self._k(t)
        return self.v[k] + self.acc[k] * (t - self.t[k])

    def position(self, t: float) -> float:
        k = self._k(t)
        tau = t - self.t[k]
        return self.x[k] + self.v[k] * tau + 0.5 * self.acc[k] * tau * tau


# ---------------------------------------------------------------- tunnel and case
@dataclass(frozen=True)
class Tunnel:
    length: float
    area: float
    perimeter: float = 0.0
    cf: float = 0.0              # skin-friction coefficient of the tunnel wall
    left: str = "wall"           # "wall" | "zero_gradient"
    right: str = "wall"


@dataclass
class Case:
    """One test case.  Everything a scheme may ask about the physics."""
    name: str
    gas: Gas
    tunnel: Tunnel
    p0: float
    T0: float
    t_end: float
    vehicle: Optional[Vehicle] = None
    motion: Optional[Motion] = None
    probes: dict = field(default_factory=dict)          # name -> x [m]
    vehicle_probes: dict = field(default_factory=dict)  # name -> xi from tail tip [m]
    initial: Optional[Callable] = None                  # x -> (rho, u, p)

    # ---- vehicle kinematics
    def speed(self, t: float) -> float:
        return self.motion.speed(t) if self.vehicle is not None else 0.0

    def x_tail(self, t: float) -> float:
        return self.motion.position(t) if self.vehicle is not None else 0.0

    # ---- geometry
    def area(self, x, t: float):
        """Free cross-section A(x, t)."""
        A = np.full(np.shape(x), self.tunnel.area, dtype=float)
        if self.vehicle is not None:
            A = A - self.vehicle.area_at(np.asarray(x) - self.x_tail(t))
        return A

    def dAdx(self, x, t: float):
        if self.vehicle is None:
            return np.zeros(np.shape(x))
        return -self.vehicle.darea_at(np.asarray(x) - self.x_tail(t))

    def free_volume(self, xa, xb, t: float):
        """Exact integral of A(x, t) from xa to xb."""
        vol = self.tunnel.area * (np.asarray(xb) - np.asarray(xa))
        if self.vehicle is not None:
            xt = self.x_tail(t)
            vol = vol - (self.vehicle.volume_upto(np.asarray(xb) - xt)
                         - self.vehicle.volume_upto(np.asarray(xa) - xt))
        return vol

    # ---- friction
    def friction(self, x, t: float, rho, u):
        """Momentum source S_m [N/m] and energy source S_E [W/m]."""
        tu = self.tunnel
        s_m = -np.sign(u) * tu.cf * 0.5 * rho * u * u * tu.perimeter
        s_e = np.zeros_like(s_m)
        if self.vehicle is not None and self.vehicle.cf != 0.0:
            sp = self.speed(t)
            v = u - sp
            per = self.vehicle.perimeter_at(np.asarray(x) - self.x_tail(t))
            f_v = -np.sign(v) * self.vehicle.cf * 0.5 * rho * v * v * per
            s_m = s_m + f_v
            s_e = sp * f_v
        return s_m, s_e

    # ---- start
    def initial_state(self, x):
        if self.initial is not None:
            return self.initial(np.asarray(x, dtype=float))
        x = np.asarray(x, dtype=float)
        rho = np.full(x.shape, self.gas.density(self.p0, self.T0))
        return rho, np.zeros(x.shape), np.full(x.shape, self.p0)
