"""Shared helpers for the analysis and figure scripts of the paper."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from tunnel1d import cases
from tunnel1d.exact import (critical_mach, vehicle_choked, vehicle_choked_profile,
                            vehicle_steady)

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "data" / "runs"
TABLES = ROOT / "data" / "tables"
FIGS = ROOT / "figures"

G, R = cases.AIR.gamma, cases.AIR.R
P0, T0 = 15.0e3, 288.15
A_T, A_V, L_V, RAMP = 19.5, 9.0, 200.0, 20.0
A_B = A_T - A_V
A0 = float(np.sqrt(G * R * T0))
RHO0 = P0 / (R * T0)
M_K = critical_mach(A_B / A_T, G)
V_CRIT_KMH = M_K * A0 * 3.6

SCHEMES = ["hllc", "moc-cubic", "moc-cubiclim", "moc-linear"]
LABEL = {"hllc": "FV (HLLC)", "moc-cubic": "MoC, cubic", "moc-cubiclim": "MoC, limited cubic",
         "moc-linear": "MoC, linear"}
# four hues checked for colour-blind separation on every pair (blue, red, aqua, yellow);
# line style and marker differ too, so no curve is told apart by colour alone
COLOR = {"hllc": "#257de0", "moc-cubic": "#ec4647", "moc-cubiclim": "#00b894",
         "moc-linear": "#f2a600"}
INK, GREY = "#191919", "#666666"
STYLE = {"hllc": "-", "moc-cubic": (0, (5, 1.5)), "moc-cubiclim": (0, (1, 1)),
         "moc-linear": (0, (4, 1.5, 1, 1.5))}
MARK = {"hllc": "o", "moc-cubic": "s", "moc-cubiclim": "D", "moc-linear": "^"}


def load(tag):
    """One saved run as a dict (None if it does not exist)."""
    f = RUNS / f"{tag}.npz"
    if not f.exists():
        return None
    d = dict(np.load(f))
    d["meta"] = json.loads(str(d["meta"]))
    d["meta"].setdefault("failed_at", None)
    return d


def exact_tube(speed_kmh):
    """Exact long-time solution for the tube case at this speed, with the
    derived quantities used in the tables."""
    sp = speed_kmh / 3.6
    s = vehicle_choked(G, R, P0, T0, sp, A_T, A_B)
    s["sp"] = sp
    if s["regime"] == "subcritical":
        rho_b, u_b, p_b = vehicle_steady(G, R, P0, T0, sp, A_T, A_B)
        s.update(p_body=float(p_b), M_body=float((sp - u_b) / np.sqrt(G * p_b / rho_b)),
                 mass_flow=RHO0 * sp * A_T, drag=0.0)
    else:
        tl = 1.0 + 0.5 * (G - 1.0)
        s["p_body"] = s["p01"] * tl ** (-G / (G - 1.0))
        s["M_body"] = 1.0
        s["drag"] = (s["p1"] - s["p2"]) * A_T - s["mass_flow"] * (s["u1"] - s["u2"])
    return s


def exact_profile(speed_kmh, xi):
    """Exact rho, u, p, Mach number relative to the vehicle at the points xi
    (measured from the tail tip) for the tube case."""
    case = cases.tube(speed_kmh=speed_kmh)
    veh = case.vehicle
    A = A_T - veh.area_at(xi)
    s = exact_tube(speed_kmh)
    sp = s["sp"]
    if s["regime"] == "subcritical":
        rho, u, p = vehicle_steady(G, R, P0, T0, sp, A_T, A)
        return rho, u, p, (sp - u) / np.sqrt(G * p / rho)
    in_tail = np.asarray(xi) < 0.5 * veh.length
    rho, u, p, M = vehicle_choked_profile(s, G, R, sp, A_B, A, in_tail)
    # behind the tail tip the air that has not passed the shock lies further back;
    # within the window the exact state is state 2 everywhere behind the tail
    return rho, u, p, M


def late(d, key, seconds=4.0):
    """Mean of a recorded series over the last `seconds` of the run."""
    t = d["t"]
    m = t >= t[-1] - seconds
    return float(np.mean(d[key][m]))


def tube_metrics(d, seconds=4.0):
    """Late-time numbers of one tube run (nan where the run broke down)."""
    meta = d["meta"]
    out = dict(scheme=meta["scheme"], dx=meta["dx"], speed_kmh=meta["speed"] * 3.6,
               failed_at=meta["failed_at"])
    keys = ("p_ahead", "u_ahead", "M_in", "p_body", "M_body", "p_behind", "u_behind",
            "mdot_ahead", "mdot_body", "mdot_behind", "drag", "mach_max", "xi_mach",
            "p_ahead_drift", "p_body_drift", "p_behind_drift")
    if meta["failed_at"] is not None:
        out.update({k: np.nan for k in keys})
        return out
    sp = meta["speed"]

    def mach(n):
        t = d["t"]
        m = t >= t[-1] - seconds
        a = np.sqrt(G * d[n + "_p"][m] / d[n + "_rho"][m])
        return float(np.mean(np.abs(d[n + "_u"][m] - sp) / a))

    t, w = d["t"], d["work"]
    m = (t >= t[-1] - seconds) & np.isfinite(w)      # a run can turn non-finite in its last step
    out["nonfinite_end"] = bool(not np.all(np.isfinite(d["rho"])))
    out.update(p_ahead=late(d, "Va_p", seconds) - P0, u_ahead=late(d, "Va_u", seconds),
               M_in=mach("Va"), p_body=late(d, "Vm_p", seconds) - P0, M_body=mach("Vm"),
               p_behind=late(d, "Vb_p", seconds) - P0, u_behind=late(d, "Vb_u", seconds),
               mdot_ahead=-late(d, "Va_mdot_rel", seconds),
               mdot_body=-late(d, "Vm_mdot_rel", seconds),
               mdot_behind=-late(d, "Vb_mdot_rel", seconds),
               drag=float((w[m][-1] - w[m][0]) / (sp * (t[m][-1] - t[m][0]))),
               mach_max=late(d, "mach_rel_max", seconds), xi_mach=late(d, "xi_mach", seconds))

    def drift(key):
        """Change between the two halves of the averaging window: mean of its
        second half minus mean of its first half."""
        fin = np.isfinite(d[key])
        a = fin & (t >= t[-1] - seconds) & (t < t[-1] - 0.5 * seconds)
        b = fin & (t >= t[-1] - 0.5 * seconds)
        return float(np.mean(d[key][b]) - np.mean(d[key][a]))

    out.update(p_ahead_drift=drift("Va_p"), p_body_drift=drift("Vm_p"), p_behind_drift=drift("Vb_p"))
    return out
