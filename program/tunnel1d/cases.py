"""The test cases.

Checks with an exact solution
    sod              shock tube
    simple_wave      smooth pressure wave of finite amplitude
    vehicle_steady   vehicle at constant speed in a long frictionless tunnel
                     (Rudolf 1998, section 6.6, table 6.2)

Cases of the paper (Rudolf 1998, section 6.10, tables 6.5 and 6.7)
    thermo1          closed tunnel, no friction
    thermo3          closed tunnel, with friction

Own cases with the same tunnel cross-section and vehicle
    fast1, fast3     the closed tunnel driven faster (no friction / friction)
    tube             the vehicle at constant speed in a long tube, with the
                     exact solutions exact.vehicle_steady / vehicle_choked

Values NOT given in Rudolf's tables and chosen here (marked ASSUMED below):
the nose and tail lengths of the THERMO vehicle, the way the vehicle perimeter
shrinks along nose and tail (model.Vehicle.perimeter_at), the positions of the
vehicle points V1..V4, and the gas constants.
"""
from __future__ import annotations

import numpy as np

from .exact import simple_wave_state
from .model import Case, Gas, Motion, Tunnel, Vehicle

AIR = Gas(gamma=1.4, R=287.0)          # ASSUMED: one gas for both schemes


def sod():
    def init(x):
        left = x < 0.5
        return (np.where(left, 1.0, 0.125), np.zeros_like(x), np.where(left, 1.0, 0.1))
    return Case("sod", AIR, Tunnel(1.0, 1.0, left="zero_gradient", right="zero_gradient"),
                p0=1.0, T0=1.0, t_end=0.2, initial=init)


SW = dict(p0=101325.0, T0=288.15, xc=300.0, width=50.0, amp=5.0, t_end=3.0, length=2000.0)


def simple_wave_u0(x):
    return SW["amp"] * np.exp(-((x - SW["xc"]) / SW["width"]) ** 2)


def simple_wave():
    rho0 = AIR.density(SW["p0"], SW["T0"])

    def init(x):
        return simple_wave_state(simple_wave_u0(x), rho0, SW["p0"], AIR.gamma)
    return Case("simple_wave", AIR, Tunnel(SW["length"], 10.0), p0=SW["p0"], T0=SW["T0"],
                t_end=SW["t_end"], initial=init)


def vehicle_steady(length=8000.0, x0=3000.0, t_acc=2.0, t_end=9.0):
    """Rudolf's table 6.2: the vehicle is brought to 100 m/s in t_acc seconds
    and then runs at constant speed; the tunnel is long enough for the start
    waves not to come back to the vehicle before t_end."""
    veh = Vehicle(length=100.0, area=8.04, perimeter=0.0, nose_len=20.0, tail_len=20.0)
    return Case("vehicle_steady", AIR, Tunnel(length, 16.08), p0=10.0e3, T0=288.15,
                t_end=t_end, vehicle=veh, motion=Motion(x0, [(t_acc, 100.0 / t_acc)]))


def _thermo(name, cf_tunnel, cf_vehicle, ramp=20.0, speed_kmh=320.0, accel=1.3072,
            t_cruise_end=100.0, t_end=200.0):
    """Closed 10 km tunnel of tables 6.5 / 6.7.  The vehicle accelerates to
    speed_kmh, runs at constant speed until t_cruise_end and brakes at the same
    rate.  Defaults = Rudolf's values; `ramp` (nose and tail length) is ASSUMED."""
    sp = speed_kmh / 3.6
    t_acc = sp / accel                                 # 68.0 s with the defaults
    lv = 200.0
    veh = Vehicle(length=lv, area=9.0, perimeter=10.5,
                  nose_len=ramp, tail_len=ramp,        # ASSUMED: not in table 6.5
                  cf=cf_vehicle)
    motion = Motion(300.0, [(t_acc, accel), (t_cruise_end - t_acc, 0.0), (t_acc, -accel)])
    return Case(name, AIR, Tunnel(10000.0, 19.5, perimeter=19.0, cf=cf_tunnel),
                p0=15.0e3, T0=288.15, t_end=t_end, vehicle=veh, motion=motion,
                probes={"T1": 0.0, "T2": 2500.0, "T3": 5000.0, "T4": 7500.0, "T5": 10000.0},
                # ASSUMED positions, measured from the tail tip: V1 behind the
                # tail, V2 and V3 alongside the body, V4 ahead of the nose
                vehicle_probes={"V1": -20.0, "V2": 0.25 * lv, "V3": 0.75 * lv, "V4": lv + 20.0})


def thermo1(**kw):
    return _thermo("thermo1", 0.0, 0.0, **kw)


def thermo3(**kw):
    return _thermo("thermo3", 0.005, 0.003, **kw)


def _fast(name, cf_tunnel, cf_vehicle, speed_kmh=600.0, accel=4.0, **kw):
    """The same closed tunnel and vehicle, driven faster (own case, not
    Rudolf's): same start and stop positions, so the run covers 8888.9 m."""
    sp = speed_kmh / 3.6
    t_cruise_end = (320.0 / 3.6) * 100.0 / sp          # same distance as THERMO-1
    t_end = t_cruise_end + sp / accel + 30.0
    return _thermo(name, cf_tunnel, cf_vehicle, speed_kmh=speed_kmh, accel=accel,
                   t_cruise_end=t_cruise_end, t_end=t_end, **kw)


def fast1(**kw):
    return _fast("fast1", 0.0, 0.0, **kw)


def fast3(**kw):
    return _fast("fast3", 0.005, 0.003, **kw)


def tube(speed_kmh=600.0, accel=20.0, t_hold=20.0, cf_tunnel=0.0, cf_vehicle=0.0,
         ramp=20.0, x0=3600.0, length=11400.0):
    """The vehicle and cross-section of THERMO-1 in a long tube: the vehicle is
    brought to speed_kmh at `accel` and then runs at constant speed for t_hold
    seconds.  The tube is long enough for nothing to come back from its ends
    to the vehicle within that time, so the flow near the vehicle tends to the
    exact solution for an endless tube."""
    sp = speed_kmh / 3.6
    lv = 200.0
    veh = Vehicle(length=lv, area=9.0, perimeter=10.5, nose_len=ramp, tail_len=ramp,
                  cf=cf_vehicle)
    t_acc = sp / accel
    return Case("tube", AIR, Tunnel(length, 19.5, perimeter=19.0, cf=cf_tunnel,
                                    left="zero_gradient", right="zero_gradient"),
                p0=15.0e3, T0=288.15, t_end=t_acc + t_hold, vehicle=veh,
                motion=Motion(x0, [(t_acc, accel)]),
                vehicle_probes={"Vb": -100.0, "V1": -20.0, "V2": 0.25 * lv, "Vm": 0.5 * lv,
                                "V3": 0.75 * lv, "V4": lv + 20.0, "Va": lv + 100.0})
