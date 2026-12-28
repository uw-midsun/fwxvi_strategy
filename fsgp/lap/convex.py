r"""Convex cross-check of the lap problem with CVXPY (optional dependency).

In distance and kinetic energy, with ``c1 = 0`` and no power limits, the lap
problem is convex:

$$
\min \sum_i \Big[\frac{F^+_i}{\eta_d} - \eta_r\eta_B F^-_i + \lambda w_i\Big]\Delta x
$$

subject to

$$
\begin{aligned}
K_{i+1} - K_i &\le \big(F^+_i - F^-_i - c_0 - \tfrac{2 c_2}{m}\bar K_i + G_i\big)\Delta x,
\qquad \bar K_i = \tfrac12 (K_i + K_{i+1}) \\
w_i &\ge (2 \bar K_i / m)^{-1/2}, \quad K \le K_{lim}, \quad
0 \le F^+ \le F_{max}, \quad 0 \le F^- \le F_{rg}, \quad K_0 = K_N .
\end{aligned}
$$

The slack in the first constraint is the friction brake. The optimum is a
lower bound for the DP at the same ``lambda`` (the DP's cell time
``2 dx/(v + v')`` is at least ``dx / v(Kbar)``).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from fsgp.config import CarParams
from fsgp.track import Track

Array = NDArray[np.float64]


def cvxpy_available() -> bool:
    """True when CVXPY can be imported."""
    try:
        import cvxpy  # noqa: F401
    except ImportError:
        return False
    return True


@dataclass(frozen=True)
class ConvexSolution:
    """Result of the convex lap problem.

    Attributes:
        speed_mps: Node speeds.
        kinetic_j: Node kinetic energies.
        drive_force_n: ``F+`` per cell.
        regen_force_n: ``F-`` per cell (positive number).
        lap_time_s: ``sum w dx``.
        energy_j: ``sum (F+/eta_d - eta_r eta_B F-) dx``.
        cost_j: Objective value.
        status: Solver status.
    """

    speed_mps: Array
    kinetic_j: Array
    drive_force_n: Array
    regen_force_n: Array
    lap_time_s: float
    energy_j: float
    cost_j: float
    status: str


def solve_convex(
    track: Track,
    car: CarParams,
    lam_w: float,
) -> ConvexSolution:
    """Solve the convex lap problem (requires CVXPY).

    Raises:
        ImportError: CVXPY is not installed.
        ValueError: ``c1 != 0`` or cornering drag is on.
    """
    import cvxpy as cp

    if car.c1_n_per_mps != 0.0 or car.cornering_drag_coeff_n_m2_per_j2 != 0.0:
        raise ValueError("the convex form needs c1 = 0 and no cornering drag")
    regen = car.regen_efficiency > 0.0
    m = car.mass_kg
    n = track.n_cells
    dx = track.cell_length_m
    g = -m * car.gravity_mps2 * np.asarray(track.sin_theta, float)
    lim = track.node_speed_limit_mps
    k_lim = np.where(np.isfinite(lim), 0.5 * m * lim**2, 0.5 * m * car.speed_max_mps**2)
    k_lim = np.minimum(k_lim, 0.5 * m * car.speed_max_mps**2)

    k = cp.Variable(n + 1)
    fp = cp.Variable(n, nonneg=True)
    fm = cp.Variable(n, nonneg=True)
    w = cp.Variable(n)
    kbar = 0.5 * (k[:-1] + k[1:])
    charge_eff = car.regen_efficiency * car.battery_efficiency
    cons = [
        k[1:] - k[:-1]
        <= (fp - fm - car.c0_n - (2.0 * car.c2_n_per_mps2 / m) * kbar + g) * dx,
        w >= cp.power(2.0 * kbar / m, -0.5),
        k <= k_lim,
        k >= 1e-3,
        fp <= car.drive_force_max_n,
        fm <= (car.regen_force_max_n if regen else 0.0),
        k[0] == k[n],
    ]
    energy = cp.sum(fp / car.drive_efficiency - charge_eff * fm) * dx
    time = cp.sum(w) * dx
    prob = cp.Problem(cp.Minimize(energy + lam_w * time), cons)
    prob.solve()
    if k.value is None:
        raise RuntimeError(f"convex lap problem failed: {prob.status}")
    kv = np.asarray(k.value, float)
    kbar_v = 0.5 * (kv[:-1] + kv[1:])
    t = float(np.sum(dx / np.sqrt(2.0 * np.maximum(kbar_v, 1e-9) / m)))
    e = float(np.sum(fp.value / car.drive_efficiency - charge_eff * fm.value) * dx)
    return ConvexSolution(
        speed_mps=np.sqrt(2.0 * np.maximum(kv, 0.0) / m),
        kinetic_j=kv,
        drive_force_n=np.asarray(fp.value, float),
        regen_force_n=np.asarray(fm.value, float),
        lap_time_s=t,
        energy_j=e,
        cost_j=float(prob.value),
        status=str(prob.status),
    )
