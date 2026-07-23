"""Configuration management for strategy simulations.

Date: 2025-11-25
Author: Midnight Sun Team #24 - MSXVI
Group: Strategy_XVI
"""

from dataclasses import dataclass, field
from datetime import date, datetime
import math
from typing import Any, Optional
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

if __package__:
    from .route import (
        ASC_2026_CHECKPOINT_HOLD_S,
        ASC_2026_END_OF_DAY_GRACE_EARLY_S,
        ASC_2026_LOOP_HOLD_S,
        ASC_2026_MAX_SPEED_MPS,
        ASC_2026_MIN_HIGHWAY_SPEED_MPS,
        ASC_2026_STAGE_LOOP_HOLD_S,
        driving_window_seconds,
    )
    from .secrets import load_solcast_api_key
    from .simulation import VehicleParams
else:  # pragma: no cover - supports running from simulation/
    from route import (
        ASC_2026_CHECKPOINT_HOLD_S,
        ASC_2026_END_OF_DAY_GRACE_EARLY_S,
        ASC_2026_LOOP_HOLD_S,
        ASC_2026_MAX_SPEED_MPS,
        ASC_2026_MIN_HIGHWAY_SPEED_MPS,
        ASC_2026_STAGE_LOOP_HOLD_S,
        driving_window_seconds,
    )
    from secrets import load_solcast_api_key
    from simulation import VehicleParams


_DEFAULT_VEHICLE = VehicleParams()


@dataclass
class SimConfig:
    """Configuration parameters for simulation and optimization."""

    # fmt: off
    # Optimization parameters
    dt: float = 1800.0          # Timestep
    integration_dt: float = 10.0  # Internal physics step; reduce for convergence checks
    horizon: float = 32400.0    # Driving time per day (s), default 9 hours
    driving_start_time: str = "09:00"
    driving_end_time: str = "18:00"
    vmin: float = ASC_2026_MIN_HIGHWAY_SPEED_MPS  # Reg 12.22, 20 mph
    vmax: float = ASC_2026_MAX_SPEED_MPS          # Reg 12.21, 65 mph
    method: str = "SLSQP"       # Optimization method
    max_iter: int = 2000        # Maximum iterations
    initial_soc: float = 1.0    # Battery SOC fraction at the selected start
    min_soc: float = 0.2        # Minimum battery reserve fraction

    # Solar-car model parameters
    vehicle_mass_kg: float = _DEFAULT_VEHICLE.mass
    drag_coefficient: float = _DEFAULT_VEHICLE.drag_coeff
    frontal_area_m2: float = _DEFAULT_VEHICLE.front_area
    rolling_resistance_coefficient: float = _DEFAULT_VEHICLE.C_RR
    solar_array_area_m2: float = _DEFAULT_VEHICLE.solar_area
    panel_efficiency: float = _DEFAULT_VEHICLE.panel_eff
    battery_capacity_wh: float = _DEFAULT_VEHICLE.bat_max_energy / 3600.0
    air_density_kg_m3: float = _DEFAULT_VEHICLE.air_density
    drivetrain_efficiency: float = _DEFAULT_VEHICLE.drive_eff
    regenerative_efficiency: float = _DEFAULT_VEHICLE.regen_eff
    auxiliary_power_w: float = _DEFAULT_VEHICLE.aux_power_W

    # Data sources
    use_solcast: bool = True               # Use live Solcast GHI data
    solcast_api_key: Optional[str] = field(
        default_factory=load_solcast_api_key, repr=False
    )
    race_start_date: str = field(
        default_factory=lambda: datetime.now(ZoneInfo("America/Chicago")).date().isoformat()
    )
    race_timezone: str = "America/Chicago"
    solcast_period_minutes: int = 30
    solcast_route_spacing_m: float = 250_000.0
    solcast_max_locations: int = 10
    solcast_max_requests: int = 20
    solcast_cache_ttl_s: float = 900.0
    solcast_timeout_s: float = 20.0
    route_dir: str = "data/asc_2026"
    route_selection_mode: str = "stops"        # "stops" or "coordinates"
    open_ended_route: bool = False             # Maximize progress to the next Stage Point
    selected_start_stop_id: str = "minneapolis-mn"
    selected_end_stop_id: str = "la-crosse-wi"
    selected_start_latitude: float = 44.97603152816941
    selected_start_longitude: float = -93.233952839689
    selected_end_latitude: float = 43.852118
    selected_end_longitude: float = -91.265937
    route_snap_max_distance_m: float = 2_000.0
    enable_optional_loops: bool = True
    checkpoint_hold_s: float = ASC_2026_CHECKPOINT_HOLD_S
    stage_hold_s: float = ASC_2026_STAGE_LOOP_HOLD_S
    loop_hold_s: float = ASC_2026_LOOP_HOLD_S
    end_of_day_grace_early_s: float = ASC_2026_END_OF_DAY_GRACE_EARLY_S
    loop_close_time: Optional[str] = None
    stage_close_time: Optional[str] = None
    enable_stationary_charging: bool = True
    # fmt: on

    def driving_window_s(self) -> float:
        """Return configured driving-window duration in seconds."""
        return driving_window_seconds(self.driving_start_time, self.driving_end_time)

    def sync_horizon_to_driving_window(self) -> None:
        """Update horizon from the configured start/end times."""
        self.horizon = self.driving_window_s()

    def validate(self) -> None:
        """Reject non-physical or internally inconsistent settings."""
        positive_values = {
            "Timestep": self.dt,
            "Integration step": self.integration_dt,
        }
        for label, value in positive_values.items():
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"{label} must be a finite positive number.")

        if self.integration_dt > self.dt:
            raise ValueError("Integration step cannot exceed the optimizer timestep.")
        if not math.isfinite(self.vmin) or self.vmin < 0.0:
            raise ValueError("Minimum speed must be a finite non-negative number.")
        if not math.isfinite(self.vmax) or self.vmax <= self.vmin:
            raise ValueError("Maximum speed must be greater than minimum speed.")
        if self.max_iter < 1:
            raise ValueError("Maximum optimizer iterations must be at least 1.")
        if not math.isfinite(self.initial_soc) or not 0.0 <= self.initial_soc <= 1.0:
            raise ValueError("Starting SOC must be between 0 and 1.")
        if not math.isfinite(self.min_soc) or not 0.0 <= self.min_soc <= 1.0:
            raise ValueError("Minimum SOC must be between 0 and 1.")
        if self.initial_soc < self.min_soc:
            raise ValueError("Starting SOC cannot be below the minimum SOC reserve.")

        positive_vehicle_values = {
            "Vehicle mass": self.vehicle_mass_kg,
            "Battery capacity": self.battery_capacity_wh,
        }
        for label, value in positive_vehicle_values.items():
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"{label} must be a finite positive number.")
        nonnegative_vehicle_values = {
            "Drag coefficient": self.drag_coefficient,
            "Frontal area": self.frontal_area_m2,
            "Rolling resistance coefficient": self.rolling_resistance_coefficient,
            "Solar array area": self.solar_array_area_m2,
            "Air density": self.air_density_kg_m3,
            "Auxiliary power": self.auxiliary_power_w,
        }
        for label, value in nonnegative_vehicle_values.items():
            if not math.isfinite(value) or value < 0.0:
                raise ValueError(f"{label} must be a finite non-negative number.")
        if (
            not math.isfinite(self.panel_efficiency)
            or not 0.0 <= self.panel_efficiency <= 1.0
        ):
            raise ValueError("Panel efficiency must be between 0 and 1.")
        if (
            not math.isfinite(self.drivetrain_efficiency)
            or not 0.0 < self.drivetrain_efficiency <= 1.0
        ):
            raise ValueError(
                "Drivetrain efficiency must be greater than 0 and at most 1."
            )
        if (
            not math.isfinite(self.regenerative_efficiency)
            or not 0.0 <= self.regenerative_efficiency <= 1.0
        ):
            raise ValueError("Regenerative efficiency must be between 0 and 1.")
        if self.route_selection_mode not in {"stops", "coordinates"}:
            raise ValueError("Route selection mode must be stops or coordinates.")
        for label, value, lower, upper in (
            ("Start latitude", self.selected_start_latitude, -90.0, 90.0),
            ("End latitude", self.selected_end_latitude, -90.0, 90.0),
            ("Start longitude", self.selected_start_longitude, -180.0, 180.0),
            ("End longitude", self.selected_end_longitude, -180.0, 180.0),
        ):
            if not math.isfinite(value) or not lower <= value <= upper:
                raise ValueError(f"{label} must be between {lower:g} and {upper:g}.")
        if (
            not math.isfinite(self.route_snap_max_distance_m)
            or self.route_snap_max_distance_m <= 0.0
        ):
            raise ValueError("Route snap distance must be a finite positive number.")

        try:
            date.fromisoformat(self.race_start_date)
        except (TypeError, ValueError) as exc:
            raise ValueError("Race start date must use YYYY-MM-DD format.") from exc
        try:
            ZoneInfo(self.race_timezone)
        except (TypeError, ZoneInfoNotFoundError) as exc:
            raise ValueError("Race timezone must be a valid IANA timezone.") from exc
        if self.solcast_period_minutes not in {5, 10, 15, 20, 30, 60}:
            raise ValueError("Solcast period must be 5, 10, 15, 20, 30, or 60 minutes.")
        if (
            not math.isfinite(self.solcast_route_spacing_m)
            or self.solcast_route_spacing_m <= 0.0
        ):
            raise ValueError("Solcast route spacing must be a finite positive number.")
        if self.solcast_max_locations < 1:
            raise ValueError("Solcast location limit must be at least one.")
        if self.solcast_max_requests < 1:
            raise ValueError("Solcast request limit must be at least one.")
        if (
            not math.isfinite(self.solcast_cache_ttl_s)
            or self.solcast_cache_ttl_s < 0.0
        ):
            raise ValueError("Solcast cache lifetime must be non-negative.")
        if not math.isfinite(self.solcast_timeout_s) or self.solcast_timeout_s <= 0.0:
            raise ValueError("Solcast timeout must be a finite positive number.")
        for label, value in {
            "Checkpoint hold": self.checkpoint_hold_s,
            "Stage hold": self.stage_hold_s,
            "Loop hold": self.loop_hold_s,
            "Early grace": self.end_of_day_grace_early_s,
        }.items():
            if not math.isfinite(value) or value < 0.0:
                raise ValueError(f"{label} must be a finite non-negative number.")

        window_s = self.driving_window_s()
        if self.end_of_day_grace_early_s >= window_s:
            raise ValueError(
                "Early grace period must be shorter than the driving window."
            )

    def display(self) -> None:
        """Display all configuration parameters with indices."""
        params = [
            ("dt", self.dt, "s", "Timestep"),
            ("integration_dt", self.integration_dt, "s", "Energy integration timestep"),
            ("horizon", self.horizon, "s", "Driving time per day"),
            ("driving_start_time", self.driving_start_time, "", "Driving start time"),
            ("driving_end_time", self.driving_end_time, "", "Driving end time"),
            ("vmin", self.vmin * 3.6, "km/h", "Minimum speed"),
            ("vmax", self.vmax * 3.6, "km/h", "Maximum speed"),
            ("method", self.method, "", "Optimization method"),
            ("max_iter", self.max_iter, "", "Max iterations"),
            ("initial_soc", self.initial_soc, "", "Starting battery SOC fraction"),
            ("min_soc", self.min_soc, "", "Minimum battery reserve fraction"),
            ("vehicle_mass_kg", self.vehicle_mass_kg, "kg", "Vehicle mass"),
            ("drag_coefficient", self.drag_coefficient, "", "Drag coefficient"),
            ("frontal_area_m2", self.frontal_area_m2, "m^2", "Frontal area"),
            (
                "rolling_resistance_coefficient",
                self.rolling_resistance_coefficient,
                "",
                "Rolling resistance coefficient",
            ),
            ("solar_array_area_m2", self.solar_array_area_m2, "m^2", "Array area"),
            ("panel_efficiency", self.panel_efficiency, "", "Panel efficiency"),
            (
                "battery_capacity_wh",
                self.battery_capacity_wh,
                "Wh",
                "Battery capacity",
            ),
            (
                "drivetrain_efficiency",
                self.drivetrain_efficiency,
                "",
                "Drivetrain efficiency",
            ),
            (
                "regenerative_efficiency",
                self.regenerative_efficiency,
                "",
                "Regenerative efficiency",
            ),
            ("auxiliary_power_w", self.auxiliary_power_w, "W", "Auxiliary load"),
            ("air_density_kg_m3", self.air_density_kg_m3, "kg/m^3", "Air density"),
            ("use_solcast", self.use_solcast, "", "Use Solcast API"),
            ("race_start_date", self.race_start_date, "", "Race start date"),
            ("race_timezone", self.race_timezone, "", "Race timezone"),
            ("route_dir", self.route_dir, "", "Route directory"),
            ("route_selection_mode", self.route_selection_mode, "", "Route selection"),
            (
                "open_ended_route",
                self.open_ended_route,
                "",
                "No endpoint / maximum route progress",
            ),
            (
                "enable_optional_loops",
                self.enable_optional_loops,
                "",
                "Enable optional loops",
            ),
        ]

        print(f"\n{'-' * 50}")
        print("Current Configuration")
        print(f"{'-' * 50}")
        for idx, (name, value, unit, description) in enumerate(params, 1):
            unit_str = f" {unit}" if unit else ""
            print(f"{idx:2d}. {description:25s} = {value}{unit_str}")
        print(f"{'-' * 50}\n")

    def vehicle_params(self) -> VehicleParams:
        """Build the physics parameters represented by this configuration."""
        return VehicleParams(
            mass=float(self.vehicle_mass_kg),
            drag_coeff=float(self.drag_coefficient),
            front_area=float(self.frontal_area_m2),
            C_RR=float(self.rolling_resistance_coefficient),
            solar_area=float(self.solar_array_area_m2),
            panel_eff=float(self.panel_efficiency),
            bat_max_energy=float(self.battery_capacity_wh) * 3600.0,
            air_density=float(self.air_density_kg_m3),
            gravity_const=_DEFAULT_VEHICLE.gravity_const,
            drive_eff=float(self.drivetrain_efficiency),
            regen_eff=float(self.regenerative_efficiency),
            aux_power_W=float(self.auxiliary_power_w),
        )

    def update_param(self, param_name: str, value: Any) -> bool:
        """Update a configuration parameter.

        Args:
            param_name: Name of the parameter to update.
            value: New value for the parameter.

        Returns:
            True if successful, False otherwise.
        """
        if hasattr(self, param_name):
            # Type conversion based on current type
            current_val = getattr(self, param_name)
            try:
                if isinstance(current_val, bool):
                    new_val = (
                        value.lower() in ("true", "1", "yes", "y")
                        if isinstance(value, str)
                        else bool(value)
                    )
                elif isinstance(current_val, int):
                    new_val = int(value)
                elif isinstance(current_val, float):
                    new_val = float(value)
                else:
                    new_val = value
                setattr(self, param_name, new_val)
                return True
            except (ValueError, AttributeError):
                return False
        return False
