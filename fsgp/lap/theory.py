r"""Closed-form results of the lap problem for constant efficiencies.

With ``R(v) = c0 + c1 v + c2 v^2`` define

$$
\phi(v) = v R(v), \qquad \psi(v) = v^2 R'(v) = c_1 v^2 + 2 c_2 v^3 .
$$

For time price $\lambda$ and net array power $s = P_s - P_{aux}$:

* hold speed ``V``: $\psi(V) = \eta_d (\lambda - s)$, on any grade;
* array-charging hold ``W`` (only for ``s > 0`` and $\eta_B < 1$):
  $\psi(W) = \eta_d (\lambda/\eta_B - s)$; between ``V`` and ``W`` the
  car follows the array with zero battery current, at the speed where
  $\phi(v) = \eta_d s$;
* regen hold ``U``: $\psi(U) = (\lambda/\eta_B - s)/\eta_r$; with
  ``s = 0``, $\psi(U) = \psi(V)/\rho$ where
  $\rho = \eta_d \eta_r \eta_B$;
* coasting down from ``V`` on level road, regen starts where
  $\rho\,\phi(v) = \phi(V) + \phi'(V)(v - V)$; without regen, friction
  braking starts at $\psi(V)/\phi'(V)$.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from scipy.optimize import brentq

from fsgp.config import CarParams


@dataclass(frozen=True)
class Resistance:
    """``R(v) = c0 + c1 v + c2 v^2`` with helper functions ``phi`` and ``psi``."""

    c0: float
    c1: float
    c2: float

    @classmethod
    def of(cls, car: CarParams) -> Resistance:
        """Build from car parameters."""
        return cls(car.c0_n, car.c1_n_per_mps, car.c2_n_per_mps2)

    def r(self, v: float) -> float:
        """Resistance force."""
        return self.c0 + self.c1 * v + self.c2 * v * v

    def phi(self, v: float) -> float:
        """Resistance power ``v R(v)``."""
        return v * self.r(v)

    def dphi(self, v: float) -> float:
        """``phi'(v) = c0 + 2 c1 v + 3 c2 v^2``."""
        return self.c0 + 2.0 * self.c1 * v + 3.0 * self.c2 * v * v

    def psi(self, v: float) -> float:
        """``v^2 R'(v) = c1 v^2 + 2 c2 v^3``."""
        return self.c1 * v * v + 2.0 * self.c2 * v**3


def _solve_increasing(f, target: float, hi: float = 1000.0) -> float:
    if not math.isfinite(target) or target <= 0.0:
        raise ValueError("no positive solution: the target must be positive")
    return brentq(lambda v: f(v) - target, 0.0, hi, xtol=1e-12, rtol=1e-14)


def psi_inverse(res: Resistance, value: float) -> float:
    """Return the speed ``v`` with ``psi(v) = value``."""
    return _solve_increasing(res.psi, value)


def hold_speed(car: CarParams, lam_w: float, net_array_w: float = 0.0) -> float:
    """Hold speed ``V``: ``psi(V) = eta_d (lambda - s)``."""
    return psi_inverse(Resistance.of(car), car.drive_efficiency * (lam_w - net_array_w))


def lambda_for_hold_speed(
    car: CarParams, speed_mps: float, net_array_w: float = 0.0
) -> float:
    """Inverse of `hold_speed`: the time price that gives ``V``."""
    return Resistance.of(car).psi(speed_mps) / car.drive_efficiency + net_array_w


def array_hold_speed(car: CarParams, lam_w: float, net_array_w: float) -> float | None:
    """Array-charging hold ``W``: ``psi(W) = eta_d (lambda/eta_B - s)``.

    Returns None unless ``s > 0`` and ``eta_B < 1``.
    """
    if net_array_w <= 0.0 or car.battery_efficiency >= 1.0:
        return None
    return psi_inverse(
        Resistance.of(car),
        car.drive_efficiency * (lam_w / car.battery_efficiency - net_array_w),
    )


def zero_current_speed(car: CarParams, net_array_w: float) -> float:
    """Speed at which the array exactly covers traction: ``phi(v) = eta_d s``."""
    return _solve_increasing(Resistance.of(car).phi, car.drive_efficiency * net_array_w)


def level_cruise_speed(car: CarParams, lam_w: float, net_array_w: float = 0.0) -> float:
    """Optimal level-road constant speed including the array-following band.

    * ``s <= 0`` or ``eta_B = 1``: ``V``.
    * otherwise: ``V`` if the car still discharges at ``V``, ``W`` if it
      charges at ``W``, else the zero-battery-current speed.
    """
    v = hold_speed(car, lam_w, net_array_w)
    w = array_hold_speed(car, lam_w, net_array_w)
    if w is None:
        return v
    z = zero_current_speed(car, net_array_w)
    if z <= v:
        return v
    if z >= w:
        return w
    return z


def regen_hold_speed(car: CarParams, lam_w: float, net_array_w: float = 0.0) -> float:
    """Regen hold ``U``: ``psi(U) = (lambda/eta_B - s)/eta_r``."""
    if car.regen_efficiency <= 0.0:
        raise ValueError("regen hold needs a positive regen efficiency")
    return psi_inverse(
        Resistance.of(car),
        (lam_w / car.battery_efficiency - net_array_w) / car.regen_efficiency,
    )


def regen_hold_from_hold(res: Resistance, hold_mps: float, rho: float) -> float:
    """``U`` from ``V`` with ``s = 0``: ``psi(U) = psi(V)/rho``."""
    return psi_inverse(res, res.psi(hold_mps) / rho)


def regen_start_speed(res: Resistance, hold_mps: float, rho: float) -> float:
    """Speed at which regen starts when coasting down from ``V`` on level road.

    Solves ``rho phi(v) = phi(V) + phi'(V) (v - V)`` for ``v < V``.
    """
    big_v = hold_mps

    def f(v: float) -> float:
        return rho * res.phi(v) - res.phi(big_v) - res.dphi(big_v) * (v - big_v)

    return brentq(f, 1e-9, big_v * (1.0 - 1e-9), xtol=1e-12)


def brake_start_speed(res: Resistance, hold_mps: float) -> float:
    """Speed at which friction braking starts without regen: ``psi(V)/phi'(V)``."""
    return res.psi(hold_mps) / res.dphi(hold_mps)


def costate_on_hold(car: CarParams) -> float:
    """``mu = -dJ/dK`` on a drive hold: ``1/eta_d``."""
    return 1.0 / car.drive_efficiency


def costate_on_regen_hold(car: CarParams) -> float:
    """``mu`` on a regen hold: ``eta_B eta_r``."""
    return car.battery_efficiency * car.regen_efficiency


def level_lap_energy(car: CarParams, length_m: float, lap_time_s: float) -> float:
    """Bus energy of a level lap at constant speed: ``L R(L/T) / eta_d``."""
    v = length_m / lap_time_s
    return length_m * Resistance.of(car).r(v) / car.drive_efficiency


def level_lap_energy_slope(car: CarParams, length_m: float, lap_time_s: float) -> float:
    """``dE/dT`` of `level_lap_energy`: ``-psi(L/T)/eta_d``, i.e. ``-lambda``."""
    v = length_m / lap_time_s
    return -Resistance.of(car).psi(v) / car.drive_efficiency
