"""Split a lap solution into control phases (power, hold, coast, regen, ...)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from fsgp.car import CarModel
from fsgp.lap.dp import LapSolution

PHASE_KINDS = (
    "power",
    "hold",
    "coast",
    "regen",
    "regen_hold",
    "array",
    "brake",
    "drive_partial",
    "regen_partial",
)


@dataclass(frozen=True)
class PhaseSegment:
    """A run of cells with the same phase kind.

    Attributes:
        kind: One of `PHASE_KINDS`.
        start_m: Distance where the phase starts.
        end_m: Distance where the phase ends.
        v_start_mps: Speed at the start.
        v_end_mps: Speed at the end.
        mean_force_n: Mean motor force over the phase.
    """

    kind: str
    start_m: float
    end_m: float
    v_start_mps: float
    v_end_mps: float
    mean_force_n: float

    @property
    def length_m(self) -> float:
        """Phase length."""
        return self.end_m - self.start_m


def classify_cells(
    sol: LapSolution, hold_tol_j: float = 1.0, force_tol_n: float = 1e-6
) -> list[str]:
    """Return the phase kind of each cell of ``sol``."""
    model = CarModel(sol.car)
    v_mean = 0.5 * (sol.speed_mps[:-1] + sol.speed_mps[1:])
    f_d = model.drive_force_limit_n(v_mean)
    f_r = model.regen_force_limit_n(v_mean)
    dk = np.diff(sol.kinetic_j)
    kinds = []
    for i, (f, b) in enumerate(zip(sol.motor_force_n, sol.brake_force_n)):
        s = sol.net_array_power_w[i]
        if b > 1e-6:
            kinds.append("brake")
        elif abs(f) <= force_tol_n:
            kinds.append("coast")
        elif f >= f_d[i] - 1e-6 * max(f_d[i], 1.0):
            kinds.append("power")
        elif f < 0.0 and f <= -f_r[i] + 1e-6 * max(f_r[i], 1.0):
            kinds.append("regen")
        elif abs(dk[i]) < hold_tol_j:
            kinds.append("hold" if f > 0.0 else "regen_hold")
        elif s > 0.0 and f > 0.0 and abs(sol.bus_power_w[i] - s) < 1e-3 * s:
            kinds.append("array")
        else:
            kinds.append("drive_partial" if f > 0.0 else "regen_partial")
    return kinds


def segments(sol: LapSolution, **kwargs) -> list[PhaseSegment]:
    """Run-length encode `classify_cells` into `PhaseSegment` s."""
    kinds = classify_cells(sol, **kwargs)
    x = sol.distance_m
    v = sol.speed_mps
    out: list[PhaseSegment] = []
    start = 0
    for i in range(1, len(kinds) + 1):
        if i == len(kinds) or kinds[i] != kinds[start]:
            out.append(
                PhaseSegment(
                    kind=kinds[start],
                    start_m=float(x[start]),
                    end_m=float(x[i]),
                    v_start_mps=float(v[start]),
                    v_end_mps=float(v[i]),
                    mean_force_n=float(np.mean(sol.motor_force_n[start:i])),
                )
            )
            start = i
    return out
