"""Dynamic-programming lap solver over (distance, kinetic energy).

Problem (per lap, closed loop, ``v(0) = v(L)``)::

    minimize  sum over cells of (l + lambda) dt
    dK/dx = F - B - R(v) + G(x),   dt/dx = 1/v
    0 <= F <= min(F_max, P_max/v),  F >= -min(F_rg, P_rg/v),  0 <= B <= B_max
    v <= v_lim(x)

where ``l`` is the battery energy rate (``P_b`` discharging, ``eta_B P_b``
charging) and ``P_b = P_m - s`` with ``s`` the net array power.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import NamedTuple

import numpy as np
from numpy.typing import ArrayLike, NDArray

from fsgp.car import CarModel
from fsgp.config import CarParams
from fsgp.track import Track

Array = NDArray[np.float64]

BIG = 1.0e15
_FEASIBLE = 0.5 * BIG
_CLOSURE_TIE_BREAK = 1.0e-2
_MAX_LAPS = 12
_LAP_TOL_J = 1.0e-6
_MAX_PASSES = 30
_PASS_TOL_J = 1.0e-4


@dataclass(frozen=True)
class DPSettings:
    """Numerical settings of the DP solver.

    Attributes:
        n_k: Number of kinetic-energy nodes.
        v_min_mps: Lowest speed on the grid (0 allows stopping).
        v_max_mps: Highest speed on the grid. Defaults to the car's top speed,
            or the highest speed limit if that is lower.
    """

    n_k: int = 400
    v_min_mps: float = 1.0
    v_max_mps: float | None = None


@dataclass(eq=False)
class LapSolution:
    """Result of a lap (or segment) solve.

    Node arrays have ``n + 1`` values, cell arrays ``n``.

    Attributes:
        track: The track solved.
        car: Car parameters.
        lam_w: Time price ``lambda``.
        net_array_power_w: Net array power ``s`` per cell.
        distance_m: Node distances.
        speed_mps: Node speeds.
        kinetic_j: Node kinetic energies.
        motor_force_n: Motor force at the wheel per cell (regen negative).
        brake_force_n: Friction brake force per cell.
        dt_s: Time spent in each cell.
        bus_power_w: Mean motor bus power per cell.
        battery_power_w: Mean battery power ``P_b = P_m - s`` per cell.
        costate: ``mu = -dJ*/dK`` at each node.
        lap_time_s: Lap time ``T``.
        bus_energy_j: Bus traction energy ``sum P_m dt``.
        objective_energy_j: Energy used in the objective, ``sum l dt``.
        cost_j: Objective value ``objective_energy + lambda T``.
        rolling_work_j: Work against rolling resistance (``c0 + c1 v``).
        aero_work_j: Work against aerodynamic drag (``c2 v^2``).
        cornering_work_j: Work against cornering drag.
        brake_work_j: Friction brake work.
        grade_work_j: Work done by gravity, ``sum G dx``.
        power_squared_integral_w2s: ``M = sum P_m^2 dt``.
        energy_swing_j: ``delta``, the largest within-lap rise of pack energy
            (for a lap, measured cyclically).
        closure_residual_j: ``K_N - K_0`` (zero for an exact periodic lap).
        k_grid_j: Kinetic-energy grid of the cost-to-go table.
        cost_to_go_j: Cost-to-go table, shape ``(n + 1, n_k)``.
    """

    track: Track
    car: CarParams
    lam_w: float
    net_array_power_w: Array
    distance_m: Array
    speed_mps: Array
    kinetic_j: Array
    motor_force_n: Array
    brake_force_n: Array
    dt_s: Array
    bus_power_w: Array
    battery_power_w: Array
    costate: Array
    lap_time_s: float
    bus_energy_j: float
    objective_energy_j: float
    cost_j: float
    rolling_work_j: float
    aero_work_j: float
    cornering_work_j: float
    brake_work_j: float
    grade_work_j: float
    power_squared_integral_w2s: float
    energy_swing_j: float
    closure_residual_j: float
    k_grid_j: Array
    cost_to_go_j: Array
    _dp: _LapDP = field(repr=False)

    @property
    def regen_energy_j(self) -> float:
        """Energy returned to the bus by regen (positive number)."""
        return float(-np.sum(np.minimum(self.bus_power_w, 0.0) * self.dt_s))

    def policy(self, cell: int, kinetic_j: ArrayLike) -> tuple[Array, Array, Array]:
        """Feedback policy from the cost-to-go table.

        When no control can keep the car legal, it brakes as hard as possible,
        or uses full power if the car is too slow to get through.

        Args:
            cell: Index of the cell the car is entering.
            kinetic_j: The car's actual kinetic energy (scalar or 1-D).

        Returns:
            ``(motor_force_n, brake_force_n, next_kinetic_j)``.
        """
        k = np.atleast_1d(np.asarray(kinetic_j, dtype=float))
        cell = cell % self.track.n_cells
        step = self._dp.step(cell, k)
        stuck = step["total"] >= _FEASIBLE
        if not stuck.any():
            return step["F"], step["B"], step["K1"]
        force, brake, k1 = self._dp.last_resort(cell, k)
        return (
            np.where(stuck, force, step["F"]),
            np.where(stuck, brake, step["B"]),
            np.where(stuck, k1, step["K1"]),
        )


class _MotorLimit(NamedTuple):
    sign: float | Array
    force_n: float | Array
    power_w: float | Array


class _LapDP:
    def __init__(
        self,
        track: Track,
        car: CarParams,
        lam_w: float,
        net_array_power_w: ArrayLike,
        settings: DPSettings,
    ) -> None:
        self.track = track
        self.params = car
        self.model = CarModel(car)
        self.lam = float(lam_w)
        self.settings = settings
        n = track.n_cells
        self.n = n
        self.dx = track.cell_length_m
        s = np.broadcast_to(np.asarray(net_array_power_w, dtype=float), (n,))
        self.s = np.array(s)
        self.G = self.model.grade_force_n(track.sin_theta)
        self.kappa = np.asarray(track.curvature_1pm, dtype=float)

        self.drive = _MotorLimit(1.0, car.drive_force_max_n, car.drive_power_max_w)
        self.regen = _MotorLimit(-1.0, 0.0, 0.0)
        if self.model.regen:
            self.regen = _MotorLimit(-1.0, car.regen_force_max_n, car.regen_power_max_w)

        v_max = settings.v_max_mps
        if v_max is None:
            v_max = min(car.speed_max_mps, float(np.max(track.speed_limit_mps)))
        self.k_lo = float(self.model.kinetic(settings.v_min_mps))
        self.k_hi = float(self.model.kinetic(v_max))
        self.k_grid = np.linspace(self.k_lo, self.k_hi, settings.n_k)
        self.dk = self.k_grid[1] - self.k_grid[0]
        lim = track.node_speed_limit_mps
        self.k_lim = np.where(np.isfinite(lim), self.model.kinetic(lim), np.inf)
        self.k_lim = np.minimum(self.k_lim, self.k_hi)
        self.k_tol = 1e-9 * max(self.k_hi, 1.0)

        self.kmin_f = np.full(n + 1, self.k_lo)
        self.kmax_f = np.full(n + 1, self.k_hi)
        self.tables = np.zeros((n + 1, settings.n_k))
        self.ext = np.zeros((n + 1, settings.n_k))
        self.slopes = np.zeros((n + 1, settings.n_k))

    def _cross_cell(
        self,
        i: int,
        k: Array,
        limit: _MotorLimit,
        brake_n: float = 0.0,
        backward: bool = False,
    ) -> tuple[Array, Array]:
        m = self.model
        way = -1.0 if backward else 1.0
        push = way * limit.sign * self.dx
        v = m.speed(k)
        other = k
        u = None
        for _ in range(_MAX_PASSES):
            k_mean = np.maximum(0.5 * (k + other), 0.0)
            passive = self.G[i] - brake_n - m.resistance_n(k_mean, self.kappa[i])
            k_passive = k + way * passive * self.dx
            if u is None:
                u = m.speed(k_passive + np.maximum(push, 0.0) * limit.force_n)
            excess = 0.5 * m.mass_kg * u * u - k_passive
            slope = np.maximum(m.mass_kg * u * (v + u) + excess, 1e-9)
            u = u - (excess * (v + u) - 2.0 * push * limit.power_w) / slope
            u = np.maximum(u, 0.0)
            v_mean = np.maximum(0.5 * (v + u), 1e-9)
            force = np.minimum(limit.force_n, limit.power_w / v_mean)
            last, other = other, k_passive + push * force
            if np.max(np.abs(other - last)) < _PASS_TOL_J:
                break
        return other, limit.sign * force

    def candidates(
        self, i: int, k: Array, k_target: ArrayLike | None = None
    ) -> dict[str, Array]:
        m = self.model
        dx = self.dx
        g = self.G[i]
        kappa = self.kappa[i]
        v = m.speed(k)
        s_i = self.s[i]
        k_lim_next = self.k_lim[i + 1]
        k_up_next = min(k_lim_next, self.kmax_f[i + 1])

        if k_target is None:
            limits = [_MotorLimit(1.0, 0.0, 0.0), self.drive]
            if m.regen:
                limits.append(self.regen)
            if s_i > 0.0:
                p_sun = min(m.params.drive_efficiency * s_i, self.drive.power_w)
                limits.append(_MotorLimit(1.0, self.drive.force_n, p_sun))
            k_force, f_force = self._cross_cell(
                i,
                np.repeat(k[:, None], len(limits), axis=1),
                _MotorLimit(*np.array(limits).T),
            )
            k_tgt = np.stack([k, np.full_like(k, k_up_next)], axis=1)
        else:
            f_force = np.zeros((len(k), 0))
            k_force = np.zeros((len(k), 0))
            k_tgt = np.broadcast_to(
                np.asarray(k_target, dtype=float), (len(k),)
            ).reshape(-1, 1)

        kbar = np.maximum(0.5 * (k[:, None] + k_tgt), 0.0)
        v_mean = 0.5 * (v[:, None] + m.speed(k_tgt))
        f_net = (k_tgt - k[:, None]) / dx + m.resistance_n(kbar, kappa) - g
        f_regen = m.regen_force_limit_n(v_mean)
        f_alloc = np.where(f_net >= 0.0, f_net, np.maximum(f_net, -f_regen))
        b_alloc = np.where(f_net >= 0.0, 0.0, f_alloc - f_net)
        f_drive = m.drive_force_limit_n(v_mean)
        ok_tgt = (f_net <= f_drive * (1.0 + 1e-12) + 1e-9) & (
            b_alloc <= m.params.brake_force_max_n + 2.0 * self.k_tol / dx
        )

        F = np.concatenate([f_force, f_alloc], axis=1)
        B = np.concatenate([np.zeros_like(f_force), b_alloc], axis=1)
        K1 = np.concatenate([k_force, k_tgt], axis=1)
        ok = np.concatenate([np.ones(f_force.shape, bool), ok_tgt], axis=1)

        v1 = m.speed(K1)
        vsum = v[:, None] + v1
        ok &= (K1 >= -1e-9) & (vsum > 1e-9)
        ok &= K1 <= k_lim_next + self.k_tol
        if k_target is None:
            ok &= K1 <= k_up_next + self.k_tol
            ok &= K1 >= self.kmin_f[i + 1] - self.k_tol
        dt = 2.0 * dx / np.maximum(vsum, 1e-12)
        vbar = 0.5 * vsum
        p_bus = m.bus_power_w(F, vbar)
        p_batt = p_bus - s_i
        l_rate = m.battery_rate_w(p_batt)
        stage = (l_rate + self.lam) * dt
        return {
            "F": F,
            "B": B,
            "K1": K1,
            "dt": dt,
            "p_bus": p_bus,
            "p_batt": p_batt,
            "stage": stage,
            "ok": ok,
        }

    def interp(self, node: int, k: Array) -> Array:
        table = self.ext[node]
        pos = (k - self.k_lo) / self.dk
        n_k = len(self.k_grid)
        inside = (pos >= -1e-9) & (pos <= n_k - 1 + 1e-9)
        pos = np.clip(pos, 0.0, n_k - 1.0)
        i0 = np.minimum(pos.astype(np.int64), n_k - 2)
        w = pos - i0
        p1 = table[i0]
        p2 = table[i0 + 1]
        d = self.slopes[node]
        d1 = d[i0]
        d2 = d[i0 + 1]
        w2 = w * w
        w3 = w2 * w
        val = (
            (2.0 * w3 - 3.0 * w2 + 1.0) * p1
            + (w3 - 2.0 * w2 + w) * d1
            + (-2.0 * w3 + 3.0 * w2) * p2
            + (w3 - w2) * d2
        )
        ok = inside & (p1 < _FEASIBLE) & (p2 < _FEASIBLE)
        return np.where(ok, val, BIG)

    def set_row(self, node: int, row: Array) -> None:
        self.tables[node] = row
        ext = _extrapolate_row(row, self.k_grid, self.kmin_f[node], self.kmax_f[node])
        self.ext[node] = ext
        self.slopes[node] = _pchip_slopes(ext)

    def evaluate(
        self, i: int, k: Array, k_target: ArrayLike | None = None
    ) -> dict[str, Array]:
        c = self.candidates(i, k, k_target)
        if k_target is not None:
            future = np.zeros_like(c["K1"])
        else:
            future = self.interp(i + 1, c["K1"])
        total = np.where(c["ok"], c["stage"] + future, BIG)
        c["total"] = np.minimum(total, BIG)
        return c

    def step(
        self, i: int, k: Array, k_target: ArrayLike | None = None
    ) -> dict[str, Array]:
        c = self.evaluate(i, k, k_target)
        best = np.argmin(c["total"], axis=1)
        rows = np.arange(len(k))
        return {key: val[rows, best] for key, val in c.items()}

    def last_resort(self, i: int, k: Array) -> tuple[Array, Array, Array]:
        too_slow = k < self.kmin_f[i]
        k_slow, f_slow = self._extreme(i, k, decelerate=True)
        k_fast, f_fast = self._extreme(i, k, decelerate=False)
        return (
            np.where(too_slow, f_fast, f_slow),
            np.where(too_slow, 0.0, self.params.brake_force_max_n),
            np.maximum(np.where(too_slow, k_fast, k_slow), 0.0),
        )

    def _extreme(
        self, i: int, k: Array, decelerate: bool, backward: bool = False
    ) -> tuple[Array, Array]:
        if decelerate:
            brake_n = self.params.brake_force_max_n
            return self._cross_cell(i, k, self.regen, brake_n, backward)
        return self._cross_cell(i, k, self.drive, backward=backward)

    def compute_bounds(
        self, k_end: float | None = None, periodic: bool = False
    ) -> None:
        n = self.n
        grid = self.k_grid
        dec = np.empty((n, len(grid)))
        acc = np.empty((n, len(grid)))
        for i in range(n):
            dec[i] = np.maximum.accumulate(self._extreme(i, grid, True)[0])
            acc[i] = np.maximum.accumulate(self._extreme(i, grid, False)[0])
        if k_end is not None:
            end_lo = end_hi = float(k_end)
        else:
            end_lo, end_hi = self.k_lo, self.k_hi
        for _ in range(3 if periodic else 1):
            self.kmin_f[n] = end_lo
            self.kmax_f[n] = end_hi
            for i in range(n - 1, -1, -1):
                upper = min(self.kmax_f[i + 1], self.k_lim[i + 1])
                lower = self.kmin_f[i + 1]
                if upper >= dec[i][-1]:
                    kmax = self.k_hi
                elif upper < dec[i][0]:
                    kmax = -np.inf
                else:
                    kmax = float(self._extreme(i, upper, True, backward=True)[0])
                if lower <= acc[i][0]:
                    kmin = self.k_lo
                elif lower > acc[i][-1]:
                    kmin = np.inf
                else:
                    kmin = float(self._extreme(i, lower, False, backward=True)[0])
                self.kmax_f[i] = kmax
                self.kmin_f[i] = kmin
            if periodic:
                end_lo, end_hi = self.kmin_f[0], self.kmax_f[0]

    def backward(self, j_end: Array, k_end_target: float | None = None) -> Array:
        self.set_row(self.n, j_end)
        for i in range(self.n - 1, -1, -1):
            if i == self.n - 1 and k_end_target is not None:
                c = self.evaluate(i, self.k_grid, k_target=k_end_target)
            else:
                c = self.evaluate(i, self.k_grid)
            self.set_row(i, np.min(c["total"], axis=1))
        return self.tables.copy()

    def forward(self, k0: float, k_end: float | None = None) -> dict[str, Array]:
        k = np.array([k0])
        steps = []
        for i in range(self.n):
            steps.append(self.step(i, k, k_end if i == self.n - 1 else None))
            k = steps[-1]["K1"]
        return {key: np.concatenate([st[key] for st in steps]) for key in steps[0]}


def _extrapolate_row(row: Array, grid: Array, kmin: float, kmax: float) -> Array:
    out = np.array(row, dtype=float)
    feas = (out < _FEASIBLE) & (grid >= kmin - 1e-9) & (grid <= kmax + 1e-9)
    idx = np.nonzero(feas)[0]
    if idx.size == 0:
        return out
    a, b = idx[0], idx[-1]
    if b > a:
        up = out[b] - out[b - 1]
        lo = out[a + 1] - out[a]
    else:
        up = lo = 0.0
    j = np.arange(len(out))
    out = np.where(j > b, out[b] + up * (j - b), out)
    out = np.where(j < a, out[a] - lo * (a - j), out)
    return out


def _pchip_slopes(y: Array) -> Array:
    delta = np.diff(y)
    feasible = (y[:-1] < _FEASIBLE) & (y[1:] < _FEASIBLE)
    delta = np.where(feasible, delta, 0.0)
    d = np.zeros_like(y)
    a = delta[:-1]
    b = delta[1:]
    same = (a * b) > 0.0
    with np.errstate(divide="ignore", invalid="ignore"):
        harmonic = np.where(same, 2.0 * a * b / (a + b), 0.0)
    d[1:-1] = harmonic
    d[0] = delta[0]
    d[-1] = delta[-1]
    return d


def _cyclic_max_rise(pack_j: Array, closed: bool) -> float:
    e = np.asarray(pack_j, dtype=float)
    if closed:
        drop = e[-1] - e[0]
        e = np.concatenate([e, e[1:] + drop])
        n = len(pack_j) - 1
    else:
        return float(np.max(e - np.minimum.accumulate(e)))
    best = 0.0
    for b in range(len(e)):
        a0 = max(0, b - n)
        rise = e[b] - np.min(e[a0 : b + 1])
        best = max(best, rise)
    return float(best)


def _build_solution(
    dp: _LapDP,
    k0: float,
    tables: Array,
    k_end_target: float | None = None,
    periodic: bool = False,
) -> LapSolution:
    sq = dp.forward(k0, k_end_target)
    if k0 > dp.k_lim[0] + dp.k_tol or np.any(sq["total"] >= _FEASIBLE):
        raise RuntimeError(
            "no feasible solution: check start and end speeds, speed limits "
            "and car limits"
        )
    K = np.concatenate([[k0], sq["K1"]])
    m = dp.model
    v = m.speed(K)
    F = sq["F"]
    B = sq["B"]
    dt = sq["dt"]
    kbar = 0.5 * (K[:-1] + K[1:])
    vbar_state = m.speed(kbar)
    rolling = m.rolling_n(vbar_state)
    aero = m.aero_n(vbar_state)
    corner = m.cornering_n(kbar, dp.kappa)
    p_bus = sq["p_bus"]
    p_batt = sq["p_batt"]
    l_dt = m.battery_rate_w(p_batt) * dt
    lap_time = float(np.sum(dt))
    obj_e = float(np.sum(l_dt))
    pack = np.concatenate([[0.0], -np.cumsum(l_dt)])

    grad = np.gradient(dp.ext, dp.dk, axis=1)
    costate = np.array([-np.interp(K[i], dp.k_grid, grad[i]) for i in range(dp.n + 1)])

    return LapSolution(
        track=dp.track,
        car=dp.params,
        lam_w=dp.lam,
        net_array_power_w=dp.s,
        distance_m=np.asarray(dp.track.distance_m),
        speed_mps=v,
        kinetic_j=K,
        motor_force_n=F,
        brake_force_n=B,
        dt_s=dt,
        bus_power_w=p_bus,
        battery_power_w=p_batt,
        costate=costate,
        lap_time_s=lap_time,
        bus_energy_j=float(np.sum(p_bus * dt)),
        objective_energy_j=obj_e,
        cost_j=obj_e + dp.lam * lap_time,
        rolling_work_j=float(np.sum(rolling) * dp.dx),
        aero_work_j=float(np.sum(aero) * dp.dx),
        cornering_work_j=float(np.sum(corner) * dp.dx),
        brake_work_j=float(np.sum(B) * dp.dx),
        grade_work_j=float(np.sum(dp.G) * dp.dx),
        power_squared_integral_w2s=float(np.sum(p_bus**2 * dt)),
        energy_swing_j=_cyclic_max_rise(pack, periodic),
        closure_residual_j=float(K[-1] - K[0]),
        k_grid_j=dp.k_grid,
        cost_to_go_j=tables,
        _dp=dp,
    )


def _closed_lap_score(dp: _LapDP, k0: Array) -> tuple[Array, Array]:
    k0 = np.asarray(k0, dtype=float)
    k = k0.copy()
    cost = np.zeros_like(k)
    for i in range(dp.n):
        if i == dp.n - 1:
            free_end = dp.step(i, k)["K1"]
            cost += _CLOSURE_TIE_BREAK * np.abs(free_end - k0)
            st = dp.step(i, k, k_target=k0)
        else:
            st = dp.step(i, k)
        cost += np.where(st["total"] < _FEASIBLE, st["stage"], BIG)
        k = st["K1"]
    return np.minimum(cost, BIG), free_end


def _periodic_start(dp: _LapDP) -> float:
    lo_k = dp.kmin_f[0]
    hi_k = min(dp.kmax_f[0], dp.k_lim[0], dp.k_lim[-1])
    if not lo_k <= hi_k:
        raise RuntimeError("no feasible periodic lap found")
    cand = np.linspace(lo_k, hi_k, 64)
    width = cand[1] - cand[0]
    cost, free_end = _closed_lap_score(dp, cand)
    for _ in range(_MAX_LAPS):
        if np.min(cost) < _FEASIBLE:
            break
        cand = np.clip(free_end, lo_k, hi_k)
        cost, free_end = _closed_lap_score(dp, cand)
    best = float(cand[np.argmin(cost)])
    best_cost = float(np.min(cost))
    while width > 1e-3:
        sub = np.linspace(max(lo_k, best - width), min(hi_k, best + width), 9)
        c, _ = _closed_lap_score(dp, sub)
        if np.min(c) < best_cost:
            best = float(sub[np.argmin(c)])
            best_cost = float(np.min(c))
        width = sub[1] - sub[0]
    if best_cost >= _FEASIBLE:
        raise RuntimeError("no feasible periodic lap found")
    return best


def solve_lap(
    track: Track,
    car: CarParams,
    lam_w: float,
    net_array_power_w: ArrayLike = 0.0,
    settings: DPSettings | None = None,
) -> LapSolution:
    """Solve the periodic lap problem ``v(0) = v(L)``.

    Args:
        track: The racing line (open feature tracks are solved as laps too).
        car: Car parameters. A regen efficiency of zero turns regen off.
        lam_w: Time price ``lambda`` (W).
        net_array_power_w: Net array power ``s = P_s - P_aux``, scalar or one
            value per cell. ``P_aux`` is not subtracted here.
        settings: Numerical settings.

    Returns:
        The lap solution.

    Raises:
        RuntimeError: When no legal lap exists.
    """
    settings = settings or DPSettings()
    dp = _LapDP(track, car, lam_w, net_array_power_w, settings)
    dp.compute_bounds(periodic=True)
    j_end = np.zeros(len(dp.k_grid))
    for lap in range(_MAX_LAPS):
        tables = dp.backward(j_end)
        j0 = tables[0]
        feasible = j0 < _FEASIBLE
        if not feasible.any():
            raise RuntimeError("no feasible lap: check speed limits and car limits")
        new_end = np.where(feasible, j0 - j0[feasible].min(), BIG)
        both = feasible & (j_end < _FEASIBLE)
        change = np.max(np.abs(new_end[both] - j_end[both])) if both.any() else np.inf
        j_end = new_end
        if lap > 0 and change < _LAP_TOL_J:
            break
    tables = dp.backward(j_end)
    k0 = _periodic_start(dp)
    return _build_solution(dp, k0, tables, k_end_target=k0, periodic=True)


def solve_segment(
    track: Track,
    car: CarParams,
    lam_w: float,
    *,
    v_start_mps: float | None = None,
    v_end_mps: float | None = None,
    net_array_power_w: ArrayLike = 0.0,
    settings: DPSettings | None = None,
) -> LapSolution:
    """Solve an open segment with optional fixed start and end speeds.

    A free end has zero terminal value. A free start picks the best start
    state. ``v_end_mps = 0`` models a stop (use ``v_min_mps = 0`` in the
    settings so the grid reaches zero speed).

    Raises:
        RuntimeError: When no legal drive meets the start and end speeds.
    """
    settings = settings or DPSettings()
    dp = _LapDP(track, car, lam_w, net_array_power_w, settings)
    k_end = None if v_end_mps is None else float(dp.model.kinetic(v_end_mps))
    dp.compute_bounds(k_end=k_end)
    tables = dp.backward(np.zeros(len(dp.k_grid)), k_end_target=k_end)
    if v_start_mps is None:
        fastest = min(dp.k_lim[0], dp.kmax_f[0])
        starts = np.append(dp.k_grid, fastest)
        cost = np.append(tables[0], dp.interp(0, np.array([fastest])))
        k0 = float(starts[np.argmin(np.where(starts <= fastest, cost, np.inf))])
    else:
        k0 = float(dp.model.kinetic(v_start_mps))
    return _build_solution(dp, k0, tables, k_end_target=k_end)
