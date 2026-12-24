"""tunnel1d - two numerical schemes for train-induced flow in a tunnel, sharing
one physical model.

    model.py    the physics (gas, tunnel, vehicle, friction): used by both schemes
    fv_hllc.py  finite-volume scheme: HLLC flux, MUSCL, SSP Runge-Kutta 2
    moc.py      method of characteristics on a fixed grid
    driver.py   runs either scheme and records the same outputs
    exact.py    exact solutions used to check both schemes
    cases.py    the test cases
"""
from .model import Gas, Tunnel, Vehicle, Motion, Case
from .fv_hllc import FVSolver
from .moc import MoCSolver
from .driver import run

__all__ = ["Gas", "Tunnel", "Vehicle", "Motion", "Case", "FVSolver", "MoCSolver", "run"]
