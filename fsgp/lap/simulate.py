"""Forward simulation of a forced phase sequence: an independent reference."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import minimize, minimize_scalar

from fsgp.car import CarModel
from fsgp.config import CarParams
from fsgp.track import Track

Array = NDArray[np.float64]

MODES = ("hold", "power", "coast", "regen", "brake_hold")


@dataclass(frozen=True)
class Phase:
    """One control phase.

    Attributes:
        mode: ``"hold"`` keeps the speed constant (drive, then regen if
            allowed, then friction brake; drive saturates at its limit),
            ``"brake_hold"`` keeps it constant with friction brakes only,
            ``"power"`` is full drive, ``"coast"`` is ``F = 0``, ``"regen"``
            is full regen.
        until_x_m: Absolute position at which the phase ends.
        until_v_mps: Speed at which the phase ends.
        direction: ``+1`` to end on an upward crossing of ``until_v_mps``,
            ``-1`` on a downward crossing. A crossing only counts after the
            speed has been strictly on the other side.
    """

    mode: str
    until_x_m: float | None = None
    until_v_mps: float | None = None
    direction: int = -1

    def __post_init__(self) -> None:
        if self.mode not in MODES:
            raise ValueError(f"unknown phase mode {self.mode!r}")


@dataclass
class PhaseResult:
    """Result of a phase simulation.

    Attributes:
        x_m: Positions of the samples.
        v_mps: Speeds at the samples.
        force_n: Motor force at the samples.
        phase_index: Phase active at each sample.
        switch_x_m: Position where each phase ended.
        switch_v_mps: Speed where each phase ended.
        time_s: Elapsed time.
        bus_energy_j: Motor bus energy.
        objective_energy_j: Battery energy in the objective.
        brake_work_j: Friction brake work.
        regen_bus_energy_j: Energy returned by regen to the bus (positive).
        cost_j: ``objective_energy + lambda time``.
        stopped: True if the car reached zero speed.
    """

    x_m: Array
    v_mps: Array
    force_n: Array
    phase_index: Array
    switch_x_m: list[float]
    switch_v_mps: list[float]
    time_s: float
    bus_energy_j: float
    objective_energy_j: float
    brake_work_j: float
    regen_bus_energy_j: float
    cost_j: float
    stopped: bool

    def speed_at(self, x_m: float) -> float:
        """Speed at a position (linear interpolation)."""
        return float(np.interp(x_m, self.x_m, self.v_mps))


class PhaseSimulator:
    """Integrates phase sequences on a track.

    Args:
        track: Track (grade per cell).
        car: Car parameters.
        lam_w: Time price.
        net_array_power_w: Net array power ``s`` (scalar or per cell).
        step_m: Nominal integration step.
    """

    def __init__(
        self,
        track: Track,
        car: CarParams,
        lam_w: float,
        net_array_power_w: ArrayLike = 0.0,
        step_m: float = 1.0,
    ) -> None:
        self.track = track
        self.model = CarModel(car)
        self.lam = float(lam_w)
        self.eta_b = car.battery_efficiency
        self.s = np.broadcast_to(
            np.asarray(net_array_power_w, float), (track.n_cells,)
        ).copy()
        self.G = self.model.grade_force_n(track.sin_theta)
        self.step = float(step_m)
        p = car
        self._m = p.mass_kg
        self._c = (
            p.c0_n,
            p.c1_n_per_mps,
            p.c2_n_per_mps2,
            p.cornering_drag_coeff_n_m2_per_j2,
        )
        self._lim = (
            p.drive_force_max_n,
            p.drive_power_max_w,
            p.regen_force_max_n if self.model.regen else 0.0,
            p.regen_power_max_w if self.model.regen else 0.0,
        )
        self._kappa = [float(c) for c in track.curvature_1pm]
        self._g = [float(g) for g in self.G]
        self._s = [float(v) for v in self.s]

    def _cell(self, x: float) -> int:
        i = int(np.searchsorted(self.track.distance_m, x, side="right") - 1)
        return min(max(i, 0), self.track.n_cells - 1)

    def _speed(self, k: float) -> float:
        return math.sqrt(2.0 * k / self._m) if k > 0.0 else 0.0

    def _resistance(self, k: float, v: float, i: int) -> float:
        c0, c1, c2, kc = self._c
        r = c0 + c1 * v + c2 * v * v
        if kc:
            r += kc * k * k * self._kappa[i] ** 2
        return r

    def _controls(
        self, phase: Phase, k: float, v: float, i: int
    ) -> tuple[float, float]:
        fd_max, pd_max, fr_max, pr_max = self._lim
        vv = max(v, 1e-9)
        f_d = min(fd_max, pd_max / vv)
        f_r = min(fr_max, pr_max / vv)
        mode = phase.mode
        if mode == "power":
            return f_d, 0.0
        if mode == "coast":
            return 0.0, 0.0
        if mode == "regen":
            return -f_r, 0.0
        need = self._resistance(k, v, i) - self._g[i]
        if need >= 0.0:
            return min(need, f_d), 0.0
        if mode == "brake_hold":
            return 0.0, -need
        f = max(need, -f_r)
        return f, f - need

    def _rates(self, phase: Phase, y: list[float], i: int):
        k = max(0.0, y[0])
        v = max(self._speed(k), 1e-6)
        f, b = self._controls(phase, k, v, i)
        dk = f - b - self._resistance(k, v, i) + self._g[i]
        p_m = float(self.model.bus_power_w(f, v))
        p_b = p_m - self._s[i]
        ell = p_b if p_b >= 0.0 else self.eta_b * p_b
        return (
            [dk, 1.0 / v, p_m / v, ell / v, b, (-p_m if p_m < 0.0 else 0.0) / v],
            f,
            b,
        )

    def run(
        self,
        phases: Sequence[Phase],
        v0_mps: float,
        x0_m: float = 0.0,
        x_end_m: float | None = None,
    ) -> PhaseResult:
        """Simulate ``phases`` from ``x0_m`` at ``v0_mps`` to ``x_end_m``.

        The last phase runs to ``x_end_m`` (default: the track end) or until
        the car stops.
        """
        m = self.model
        x_end = self.track.length_m if x_end_m is None else float(x_end_m)
        x = float(x0_m)
        y = [float(m.kinetic(v0_mps)), 0.0, 0.0, 0.0, 0.0, 0.0]
        xs, vs, fs, ps = [x], [float(v0_mps)], [], []
        switch_x: list[float] = []
        switch_v: list[float] = []
        stopped = False
        bounds = self.track.distance_m
        for p_idx, phase in enumerate(phases):
            target_x = x_end if phase.until_x_m is None else min(phase.until_x_m, x_end)
            armed = False
            if phase.until_v_mps is not None:
                side = np.sign(self._speed(y[0]) - phase.until_v_mps)
                armed = side == -phase.direction
            last = p_idx == len(phases) - 1
            while x < target_x - 1e-9:
                i = self._cell(x + 1e-9)
                nxt = float(bounds[i + 1]) if i + 1 < len(bounds) else x_end
                h = min(self.step, target_x - x, nxt - x)
                if phase.mode in ("hold", "brake_hold"):
                    rate, f, b = self._rates(phase, y, i)
                    if abs(rate[0]) < 1e-9 and y[0] > 0.0:
                        h = min(target_x - x, nxt - x)
                        y = [a + h * d for a, d in zip(y, rate)]
                        x += h
                        xs.append(x)
                        vs.append(self._speed(y[0]))
                        fs.append(f)
                        ps.append(p_idx)
                        continue
                y_new, f, b = self._rk4(phase, x, y, h, i)
                if y_new[0] <= 1e-9:
                    rate, f, b = self._rates(phase, y, i)
                    decel = max(-rate[0], 1e-9)
                    dist = y[0] / decel
                    frac = dist / h
                    y = [a + (bn - a) * frac for a, bn in zip(y, y_new)]
                    y[0] = 0.0
                    x = x + dist
                    xs.append(x)
                    vs.append(0.0)
                    fs.append(f)
                    ps.append(p_idx)
                    stopped = True
                    break
                v_new = self._speed(y_new[0])
                if phase.until_v_mps is not None:
                    side = np.sign(v_new - phase.until_v_mps)
                    if armed and side in (phase.direction, 0.0):
                        h_hit = self._crossing(phase, x, y, h, i)
                        y, f, b = self._rk4(phase, x, y, h_hit, i)
                        x += h_hit
                        xs.append(x)
                        vs.append(self._speed(y[0]))
                        fs.append(f)
                        ps.append(p_idx)
                        break
                    if side == -phase.direction:
                        armed = True
                x += h
                y = y_new
                xs.append(x)
                vs.append(v_new)
                fs.append(f)
                ps.append(p_idx)
            switch_x.append(x)
            switch_v.append(self._speed(y[0]))
            if stopped or (x >= x_end - 1e-9 and not last):
                break
        cost = y[3] + self.lam * y[1]
        return PhaseResult(
            x_m=np.array(xs),
            v_mps=np.array(vs),
            force_n=np.array(fs + fs[-1:]),
            phase_index=np.array(ps + ps[-1:]),
            switch_x_m=switch_x,
            switch_v_mps=switch_v,
            time_s=float(y[1]),
            bus_energy_j=float(y[2]),
            objective_energy_j=float(y[3]),
            brake_work_j=float(y[4]),
            regen_bus_energy_j=float(y[5]),
            cost_j=float(cost),
            stopped=stopped,
        )

    def _rk4(self, phase, x, y, h, i):
        k1, f, b = self._rates(phase, y, i)
        y2 = [a + 0.5 * h * d for a, d in zip(y, k1)]
        k2, _, _ = self._rates(phase, y2, i)
        y3 = [a + 0.5 * h * d for a, d in zip(y, k2)]
        k3, _, _ = self._rates(phase, y3, i)
        y4 = [a + h * d for a, d in zip(y, k3)]
        k4, _, _ = self._rates(phase, y4, i)
        out = [
            a + h / 6.0 * (d1 + 2.0 * d2 + 2.0 * d3 + d4)
            for a, d1, d2, d3, d4 in zip(y, k1, k2, k3, k4)
        ]
        v0, v1 = self._speed(y[0]), self._speed(out[0])
        if min(v0, v1) < 0.5 * max(v0, v1):
            # 1/v is singular at rest, so use the time at constant acceleration.
            dt = 2.0 * h / (v0 + v1)
            p_b = (out[2] - y[2]) / dt - self._s[i]
            out[1] = y[1] + dt
            out[3] = y[3] + (p_b if p_b >= 0.0 else self.eta_b * p_b) * dt
        return out, f, b

    def _crossing(self, phase, x, y, h, i) -> float:
        target = phase.until_v_mps
        lo, hi = 0.0, h
        v_lo = self._speed(y[0]) - target
        for _ in range(40):
            mid = 0.5 * (lo + hi)
            y_mid, _, _ = self._rk4(phase, x, y, mid, i)
            v_mid = self._speed(y_mid[0]) - target
            if np.sign(v_mid) == np.sign(v_lo) and v_mid != 0.0:
                lo, v_lo = mid, v_mid
            else:
                hi = mid
        return hi


def hold_cost(
    car: CarParams,
    lam_w: float,
    track: Track,
    speed_mps: float,
) -> tuple[float, float]:
    """Cost and objective energy of holding ``speed_mps`` over the whole track,
    counting negative wheel force at ``1/eta_d`` (the infeasible ideal).

    Returns:
        ``(cost_j, energy_j)``.
    """
    m = CarModel(car)
    r = float(m.resistance_n(m.kinetic(speed_mps)))
    g = m.grade_force_n(track.sin_theta)
    energy = float(np.sum((r - g) * track.cell_length_m) / car.drive_efficiency)
    t = track.length_m / speed_mps
    return energy + lam_w * t, energy


def optimize_switches(
    cost: Callable[[Array], float],
    x0: Sequence[float],
    bounds: Sequence[tuple[float, float]],
    xatol: float = 0.05,
    step: float = 20.0,
) -> tuple[Array, float]:
    """Minimize a phase-family cost over its switch points.

    One parameter uses bounded Brent search; more use Nelder-Mead from ``x0``
    with an initial simplex of size ``step``.

    Returns:
        ``(best_parameters, best_cost)``.
    """
    if len(x0) == 1:
        res = minimize_scalar(
            lambda p: cost(np.array([p])),
            bounds=bounds[0],
            method="bounded",
            options={"xatol": xatol},
        )
        return np.array([res.x]), float(res.fun)

    lo = np.array([b[0] for b in bounds])
    hi = np.array([b[1] for b in bounds])

    def clipped(p: Array) -> float:
        q = np.clip(p, lo, hi)
        return cost(q) + 1e3 * float(np.sum(np.abs(q - p)))

    start = np.asarray(x0, float)
    simplex = np.vstack([start] + [start + step * e for e in np.eye(len(start))])
    res = minimize(
        clipped,
        start,
        method="Nelder-Mead",
        options={
            "xatol": xatol,
            "fatol": 1e-4,
            "maxiter": 4000,
            "initial_simplex": simplex,
        },
    )
    return np.clip(res.x, lo, hi), float(res.fun)
