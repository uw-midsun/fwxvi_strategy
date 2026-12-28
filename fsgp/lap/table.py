"""Lambda sweeps, the lower convex envelope ``E_lap(T)`` and the LapTable.

Production tables are built with array and auxiliary power at zero and
``eta_B = 1``; the planner adds those terms.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from fsgp.config import CarParams
from fsgp.lap.dp import DPSettings, LapSolution, solve_lap
from fsgp.track import Track

Array = NDArray[np.float64]

TABLE_FORMAT_VERSION = 3
_LIMIT_GATE = 0.9


@dataclass(frozen=True)
class SweepPoint:
    """One lap of a lambda sweep.

    Attributes:
        lam_w: Time price.
        lap_time_s: ``T``.
        energy_j: Objective energy (equals bus energy for production tables).
        bus_energy_j: Bus traction energy.
        power_squared_integral_w2s: ``M``.
        energy_swing_j: ``delta``.
        rolling_work_j: Rolling resistance work.
        aero_work_j: Aerodynamic work.
    """

    lam_w: float
    lap_time_s: float
    energy_j: float
    bus_energy_j: float
    power_squared_integral_w2s: float
    energy_swing_j: float
    rolling_work_j: float
    aero_work_j: float

    @classmethod
    def of(cls, sol: LapSolution) -> SweepPoint:
        """Summarize a lap solution."""
        return cls(
            lam_w=sol.lam_w,
            lap_time_s=sol.lap_time_s,
            energy_j=sol.objective_energy_j,
            bus_energy_j=sol.bus_energy_j,
            power_squared_integral_w2s=sol.power_squared_integral_w2s,
            energy_swing_j=sol.energy_swing_j,
            rolling_work_j=sol.rolling_work_j,
            aero_work_j=sol.aero_work_j,
        )


def sweep(
    track: Track,
    car: CarParams,
    lams_w: Sequence[float],
    *,
    net_array_power_w=0.0,
    settings: DPSettings | None = None,
) -> list[SweepPoint]:
    """Solve the lap at each ``lambda`` (sorted ascending)."""
    if min(lams_w) <= 0.0:
        raise ValueError("every lambda must be positive")
    out = []
    for lam in sorted(float(x) for x in lams_w):
        sol = solve_lap(
            track,
            car,
            lam,
            net_array_power_w=net_array_power_w,
            settings=settings,
        )
        out.append(SweepPoint.of(sol))
    return out


def monotonicity_violations(
    points: Sequence[SweepPoint], tol_s: float = 1e-6
) -> list[int]:
    """Indices ``k`` where ``T`` increases from ``lambda_k`` to ``lambda_{k+1}``."""
    pts = sorted(points, key=lambda p: p.lam_w)
    return [
        k
        for k in range(len(pts) - 1)
        if pts[k + 1].lap_time_s > pts[k].lap_time_s + tol_s
    ]


@dataclass(frozen=True)
class Envelope:
    """Lower convex envelope of ``E(T)`` with per-vertex lap data.

    Vertices are sorted by increasing ``T`` (decreasing ``lambda``).

    Attributes:
        lap_time_s: Vertex lap times.
        energy_j: Vertex energies.
        lam_w: Vertex time prices.
        power_squared_integral_w2s: Vertex ``M``.
        energy_swing_j: Vertex ``delta``.
        rolling_work_j: Vertex rolling work.
        aero_work_j: Vertex aerodynamic work.
    """

    lap_time_s: Array
    energy_j: Array
    lam_w: Array
    power_squared_integral_w2s: Array
    energy_swing_j: Array
    rolling_work_j: Array
    aero_work_j: Array

    @classmethod
    def from_points(cls, points: Sequence[SweepPoint]) -> Envelope:
        """Lower convex hull of the sweep points in the ``(T, E)`` plane."""
        pts = sorted(points, key=lambda p: (p.lap_time_s, p.energy_j))
        hull: list[SweepPoint] = []
        for p in pts:
            while len(hull) >= 2:
                a, b = hull[-2], hull[-1]
                cross = (b.lap_time_s - a.lap_time_s) * (p.energy_j - a.energy_j) - (
                    b.energy_j - a.energy_j
                ) * (p.lap_time_s - a.lap_time_s)
                if cross <= 0.0:
                    hull.pop()
                else:
                    break
            hull.append(p)
        while len(hull) >= 2 and hull[-1].energy_j >= hull[-2].energy_j:
            hull.pop()

        def arr(name: str) -> Array:
            return np.array([getattr(p, name) for p in hull], dtype=float)

        return cls(
            lap_time_s=arr("lap_time_s"),
            energy_j=arr("energy_j"),
            lam_w=arr("lam_w"),
            power_squared_integral_w2s=arr("power_squared_integral_w2s"),
            energy_swing_j=arr("energy_swing_j"),
            rolling_work_j=arr("rolling_work_j"),
            aero_work_j=arr("aero_work_j"),
        )

    @property
    def t_range_s(self) -> tuple[float, float]:
        """Fastest and slowest lap time covered."""
        return float(self.lap_time_s[0]), float(self.lap_time_s[-1])

    def chord_slopes(self) -> Array:
        """``dE/dT`` of each envelope edge (negative)."""
        return np.diff(self.energy_j) / np.diff(self.lap_time_s)

    def energy(self, lap_time_s) -> Array:
        """``E(T)`` on the envelope (piecewise linear).

        Outside the range returns ``nan``.
        """
        t = np.asarray(lap_time_s, dtype=float)
        lo, hi = self.t_range_s
        e = np.interp(t, self.lap_time_s, self.energy_j)
        return np.where((t >= lo - 1e-9) & (t <= hi + 1e-9), e, np.nan)

    def lam_prime(self, lap_time_s) -> Array:
        """``lambda'(T) = -dE/dT``.

        Between two vertices, ``lambda'`` follows the power of ``T`` that joins
        their ``lambda``. Once a limit stops the car from going faster, a larger
        ``lambda`` gives the same lap and is no longer the slope there. The
        chord is then flatter than the two ``lambda`` imply, and the chord slope
        gives the faster end instead.
        """
        t = np.asarray(lap_time_s, dtype=float)
        lam = np.full(t.shape, self.lam_w[0])
        if len(self.lap_time_s) >= 2:
            idx = np.clip(
                np.searchsorted(self.lap_time_s, t, side="right") - 1,
                0,
                len(self.lap_time_s) - 2,
            )
            slope = -self.chord_slopes()[idx]
            fast, slow = self.lam_w[idx], self.lam_w[idx + 1]
            from_chord = np.maximum(slope**2 / slow, slow)
            fast = np.where(from_chord < _LIMIT_GATE * fast, from_chord, fast)
            t_fast, t_slow = self.lap_time_s[idx], self.lap_time_s[idx + 1]
            part = np.log(t_slow / t) / np.log(t_slow / t_fast)
            lam = slow * (fast / slow) ** part
        lo, hi = self.t_range_s
        return np.where((t >= lo - 1e-9) & (t <= hi + 1e-9), lam, np.nan)


def inputs_hash(
    track: Track,
    car: CarParams,
    lams_w: Sequence[float],
    settings: DPSettings,
    net_array_power_w: float,
) -> str:
    """SHA-256 of everything a LapTable depends on."""
    h = hashlib.sha256()
    h.update(f"format={TABLE_FORMAT_VERSION};closed={track.closed}".encode())
    for arr in (
        track.distance_m,
        track.sin_theta,
        track.curvature_1pm,
        np.where(np.isfinite(track.speed_limit_mps), track.speed_limit_mps, -1.0),
    ):
        h.update(np.ascontiguousarray(arr, dtype="<f8").tobytes())
    for inputs in (car, settings):
        # 310 and 310.0 are equal but print differently.
        values = {
            name: None if value is None else float(value)
            for name, value in dataclasses.asdict(inputs).items()
        }
        h.update(json.dumps(values, sort_keys=True).encode())
    h.update(np.asarray(sorted(lams_w), dtype="<f8").tobytes())
    h.update(f"s={float(net_array_power_w)!r}".encode())
    return h.hexdigest()


@dataclass(frozen=True)
class LapTable:
    """``E_lap(T)`` envelopes for regen on and regen off.

    Attributes:
        track_name: Name of the racing line.
        lap_length_m: Lap length.
        inputs_hash: `inputs_hash` of the inputs.
        sweep_on: Raw sweep with regen.
        sweep_off: Raw sweep without regen.
        metadata: How the table was built.
        regen_on: Envelope of ``sweep_on``.
        regen_off: Envelope of ``sweep_off`` (used when the pack is within
            ``delta`` of full).
    """

    track_name: str
    lap_length_m: float
    inputs_hash: str
    sweep_on: tuple[SweepPoint, ...]
    sweep_off: tuple[SweepPoint, ...]
    metadata: dict = field(default_factory=dict)
    regen_on: Envelope = field(init=False)
    regen_off: Envelope = field(init=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "regen_on", Envelope.from_points(self.sweep_on))
        object.__setattr__(self, "regen_off", Envelope.from_points(self.sweep_off))

    def envelope(self, regen: bool = True) -> Envelope:
        """The regen-on or regen-off envelope."""
        return self.regen_on if regen else self.regen_off

    def energy(self, lap_time_s, regen: bool = True) -> Array:
        """``E(T)``."""
        return self.envelope(regen).energy(lap_time_s)

    def lam_prime(self, lap_time_s, regen: bool = True) -> Array:
        """``lambda'(T) = -dE/dT``."""
        return self.envelope(regen).lam_prime(lap_time_s)

    def save(self, path: str | Path) -> None:
        """Write the table as JSON."""
        data = {
            "format_version": TABLE_FORMAT_VERSION,
            "track_name": self.track_name,
            "lap_length_m": self.lap_length_m,
            "inputs_hash": self.inputs_hash,
            "sweep_on": [dataclasses.asdict(p) for p in self.sweep_on],
            "sweep_off": [dataclasses.asdict(p) for p in self.sweep_off],
            "metadata": self.metadata,
        }
        Path(path).write_text(json.dumps(data, indent=1), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path, expected_hash: str | None = None) -> LapTable:
        """Read a table; reject it if ``expected_hash`` is given and differs."""
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if data.get("format_version") != TABLE_FORMAT_VERSION:
            raise ValueError(f"{path}: unsupported LapTable format")
        if expected_hash is not None and data["inputs_hash"] != expected_hash:
            raise ValueError(f"{path}: LapTable inputs hash does not match")
        return cls(
            track_name=data["track_name"],
            lap_length_m=float(data["lap_length_m"]),
            inputs_hash=data["inputs_hash"],
            sweep_on=tuple(SweepPoint(**p) for p in data["sweep_on"]),
            sweep_off=tuple(SweepPoint(**p) for p in data["sweep_off"]),
            metadata=data.get("metadata", {}),
        )


def build_lap_table(
    track: Track,
    car: CarParams,
    lams_w: Sequence[float],
    settings: DPSettings | None = None,
) -> LapTable:
    """Build a production LapTable (``s = 0``, ``eta_B = 1``) for both regen modes."""
    settings = settings or DPSettings()
    ideal_pack = car.replace(battery_efficiency=1.0)
    no_regen = ideal_pack.replace(regen_efficiency=0.0)
    on = sweep(track, ideal_pack, lams_w, settings=settings)
    off = sweep(track, no_regen, lams_w, settings=settings)
    return LapTable(
        track_name=track.name,
        lap_length_m=track.length_m,
        inputs_hash=inputs_hash(track, car, lams_w, settings, 0.0),
        sweep_on=tuple(on),
        sweep_off=tuple(off),
        metadata={
            "battery_efficiency": 1.0,
            "net_array_power_w": 0.0,
            "monotonicity_violations_on": monotonicity_violations(on),
            "monotonicity_violations_off": monotonicity_violations(off),
        },
    )
