"""Car model for the lap optimizer: resistance, actuator limits and losses.

State is kinetic energy ``K = m v^2 / 2``. Controls are the motor force at the
wheel ``F`` (drive positive, regen negative) and the friction brake ``B >= 0``.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

from fsgp.config import CarParams

Array = NDArray[np.float64]


class CarModel:
    """Vectorized physics of one car.

    Args:
        params: Vehicle parameters. A regen efficiency of zero turns regen off.
    """

    def __init__(self, params: CarParams) -> None:
        self.params = params
        self.regen = params.regen_efficiency > 0.0
        self.mass_kg = params.mass_kg
        self.c0 = params.c0_n
        self.c1 = params.c1_n_per_mps
        self.c2 = params.c2_n_per_mps2
        self.kc = params.cornering_drag_coeff_n_m2_per_j2

    def speed(self, kinetic_j: ArrayLike) -> Array:
        """Return speed from kinetic energy (negative energies clip to zero)."""
        k = np.maximum(np.asarray(kinetic_j, dtype=float), 0.0)
        return np.sqrt(2.0 * k / self.mass_kg)

    def kinetic(self, speed_mps: ArrayLike) -> Array:
        """Return kinetic energy from speed."""
        v = np.asarray(speed_mps, dtype=float)
        return 0.5 * self.mass_kg * v * v

    def rolling_n(self, speed_mps: ArrayLike) -> Array:
        """Return rolling resistance ``c0 + c1 v``."""
        return self.c0 + self.c1 * np.asarray(speed_mps, dtype=float)

    def aero_n(self, speed_mps: ArrayLike) -> Array:
        """Return aerodynamic drag ``c2 v^2``."""
        v = np.asarray(speed_mps, dtype=float)
        return self.c2 * v * v

    def cornering_n(self, kinetic_j: ArrayLike, curvature_1pm: ArrayLike) -> Array:
        """Return cornering drag ``k_c K^2 kappa^2`` (zero by default)."""
        if self.kc == 0.0:
            return np.zeros(np.broadcast(kinetic_j, curvature_1pm).shape)
        k = np.asarray(kinetic_j, dtype=float)
        kappa = np.asarray(curvature_1pm, dtype=float)
        return self.kc * k * k * kappa * kappa

    def resistance_n(
        self, kinetic_j: ArrayLike, curvature_1pm: ArrayLike = 0.0
    ) -> Array:
        """Return total resistance ``R`` at kinetic energy ``K``."""
        v = self.speed(kinetic_j)
        return (
            self.rolling_n(v)
            + self.aero_n(v)
            + self.cornering_n(kinetic_j, curvature_1pm)
        )

    def grade_force_n(self, sin_theta: ArrayLike) -> Array:
        """Return the gravity force along the path ``G = -m g sin(theta)``."""
        return -self.mass_kg * self.params.gravity_mps2 * np.asarray(sin_theta, float)

    def drive_force_limit_n(self, speed_mps: ArrayLike) -> Array:
        """Return ``min(F_max, P_max / v)``."""
        v = np.maximum(np.asarray(speed_mps, dtype=float), 1e-9)
        p = self.params
        return np.minimum(p.drive_force_max_n, p.drive_power_max_w / v)

    def regen_force_limit_n(self, speed_mps: ArrayLike) -> Array:
        """Return ``min(F_rg, P_rg / v)`` (zero when regen is off)."""
        v = np.maximum(np.asarray(speed_mps, dtype=float), 1e-9)
        if not self.regen:
            return np.zeros_like(v)
        p = self.params
        return np.minimum(p.regen_force_max_n, p.regen_power_max_w / v)

    def bus_power_w(self, force_n: ArrayLike, speed_mps: ArrayLike) -> Array:
        """Return ``F v / eta_d`` when driving and ``eta_r F v`` when regenerating."""
        force = np.asarray(force_n, dtype=float)
        wheel_w = force * np.asarray(speed_mps, dtype=float)
        return np.where(
            force >= 0.0,
            wheel_w / self.params.drive_efficiency,
            wheel_w * self.params.regen_efficiency,
        )

    def battery_rate_w(self, battery_power_w: ArrayLike) -> Array:
        """Return the battery energy rate ``l``.

        ``l = P_b`` when discharging and ``eta_B P_b`` when charging.
        """
        pb = np.asarray(battery_power_w, dtype=float)
        return np.where(pb >= 0.0, pb, self.params.battery_efficiency * pb)
