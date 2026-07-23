from types import SimpleNamespace
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from simulation.config import SimConfig
from simulation.optimizer import OptimizationInfeasibleError
import simulation.scenarios as scenarios_module
from simulation.scenarios import (
    _elapsed_to_distance,
    _find_route_completion_profile,
    _loop_planning_speed,
    _selected_route_slice,
)
from simulation.simulation import SimResult, VehicleParams, simulate


def _zeros(values, *args):
    del args
    return np.zeros_like(np.asarray(values, dtype=float))


class OptimizerScenarioTests(unittest.TestCase):
    def test_loop_planning_speed_uses_optimized_route_average_within_limits(self):
        config = SimConfig(vmin=8.0, vmax=20.0)

        self.assertEqual(_loop_planning_speed([10.0, 14.0, 18.0], config), 14.0)
        self.assertEqual(_loop_planning_speed([30.0, 40.0], config), 20.0)
        self.assertEqual(_loop_planning_speed([], config), 8.0)

    def test_non_adjacent_stop_range_is_rejected_instead_of_skipping_holds(self):
        route = SimpleNamespace(
            stops=[
                SimpleNamespace(id="start"),
                SimpleNamespace(id="checkpoint"),
                SimpleNamespace(id="finish"),
            ],
            route_slice=lambda *_args: self.fail("route_slice should not be called"),
        )
        config = SimConfig(
            route_selection_mode="stops",
            selected_start_stop_id="start",
            selected_end_stop_id="finish",
        )

        with self.assertRaisesRegex(ValueError, "intermediate mandatory holds"):
            _selected_route_slice(route, config)

    def test_open_ended_selection_ignores_configured_end_and_uses_stage_boundary(self):
        expected = object()
        called = []
        route = SimpleNamespace(
            route_slice_to_next_stage=lambda start_id: (
                called.append(start_id) or expected
            )
        )
        config = SimConfig(
            route_selection_mode="stops",
            open_ended_route=True,
            selected_start_stop_id="start",
            selected_end_stop_id="ignored-end",
        )

        self.assertIs(_selected_route_slice(route, config), expected)
        self.assertEqual(called, ["start"])

    def test_test_scenario_does_not_simulate_an_infeasible_optimizer_result(self):
        scenarios_module._require_optimizer()
        messages = []
        config = SimConfig(
            dt=10.0,
            integration_dt=10.0,
            horizon=20.0,
            vmin=1.0,
            vmax=2.0,
            min_soc=0.9,
        )
        test_path = str(Path(__file__).with_name("test1.csv"))

        with (
            patch.object(
                scenarios_module,
                "optimize_velocity",
                side_effect=OptimizationInfeasibleError("no feasible profile"),
            ),
            patch.object(scenarios_module, "simulate") as simulate_mock,
        ):
            with self.assertRaisesRegex(
                OptimizationInfeasibleError, "no feasible profile"
            ):
                scenarios_module.run_test_scenario(
                    test_path,
                    config,
                    method="SLSQP",
                    log_fn=messages.append,
                    iter_log_fn=messages.append,
                )

        simulate_mock.assert_not_called()
        self.assertFalse(any("Optimization complete" in msg for msg in messages))
        self.assertFalse(any(msg == "Simulating..." for msg in messages))

    def test_elapsed_to_distance_uses_internal_simulation_timestamps(self):
        result = SimResult(
            final_distance_m=30.0,
            final_soc_J=100.0,
            traces={
                "distance_m": np.asarray([0.0, 10.0, 20.0, 30.0]),
                "time_s": np.asarray([0.0, 2.0, 4.0, 6.0]),
            },
        )

        self.assertEqual(_elapsed_to_distance(result, 20.0, dt=10.0), 4.0)
        self.assertEqual(_elapsed_to_distance(result, 40.0, dt=10.0), 6.0)

    def test_impossible_route_profile_never_exceeds_driving_window(self):
        messages = []
        config = SimConfig(
            dt=10.0,
            integration_dt=2.0,
            vmin=1.0,
            vmax=2.0,
            min_soc=0.0,
            driving_start_time="09:00",
        )
        params = VehicleParams(bat_max_energy=1.0e12, solar_area=0.0)

        speeds, value = _find_route_completion_profile(
            config=config,
            route_distance_m=100.0,
            driving_window_s=30.0,
            theta_fn=_zeros,
            ghi_fn=_zeros,
            params=params,
            log=messages.append,
            iter_log_fn=messages.append,
        )

        self.assertEqual(len(speeds), 3)
        self.assertLessEqual(len(speeds) * config.dt, 30.0)
        np.testing.assert_allclose(speeds, config.vmax)
        self.assertLess(value, 0.0)
        self.assertTrue(any("cannot be completed at vmax" in msg for msg in messages))

    def test_driving_window_shorter_than_timestep_is_rejected(self):
        config = SimConfig(dt=10.0, vmin=1.0, vmax=2.0, min_soc=0.0)
        with self.assertRaisesRegex(ValueError, "at least one full timestep"):
            _find_route_completion_profile(
                config=config,
                route_distance_m=1.0,
                driving_window_s=5.0,
                theta_fn=_zeros,
                ghi_fn=_zeros,
                params=VehicleParams(),
                log=lambda message: None,
                iter_log_fn=lambda message: None,
            )

    def test_energy_limited_fallback_is_a_verified_safe_partial_profile(self):
        messages = []
        config = SimConfig(
            dt=10.0,
            integration_dt=10.0,
            vmin=1.0,
            vmax=2.0,
            min_soc=0.5,
            driving_start_time="09:00",
        )
        params = VehicleParams(
            mass=1.0,
            drag_coeff=0.0,
            C_RR=0.0,
            solar_area=0.0,
            bat_max_energy=100_000.0,
            drive_eff=1.0,
            aux_power_W=1_200.0,
        )

        speeds, _ = _find_route_completion_profile(
            config=config,
            route_distance_m=100.0,
            driving_window_s=50.0,
            theta_fn=_zeros,
            ghi_fn=_zeros,
            params=params,
            log=messages.append,
            iter_log_fn=messages.append,
        )
        result = simulate(
            speeds,
            config.dt,
            0.0,
            _zeros,
            _zeros,
            params,
            integration_dt=config.integration_dt,
        )

        self.assertLess(result.final_distance_m, 100.0)
        self.assertGreater(result.final_distance_m, 0.0)
        self.assertGreaterEqual(
            np.min(result.traces["Ebat_raw_J"]),
            config.min_soc * params.bat_max_energy,
        )
        self.assertTrue(any("verified safe partial" in msg for msg in messages))

    def test_maximum_progress_optimizer_uses_route_cap_and_starting_soc(self):
        scenarios_module._require_optimizer()
        config = SimConfig(
            dt=10.0,
            integration_dt=5.0,
            vmin=1.0,
            vmax=3.0,
            initial_soc=0.63,
            min_soc=0.2,
        )
        params = VehicleParams(bat_max_energy=1_000.0)
        captured = []

        def fake_optimize(opt_cfg, *args, **kwargs):
            del args, kwargs
            captured.append(opt_cfg)
            return np.full(4, 2.0), -80.0

        with patch.object(
            scenarios_module, "optimize_velocity", side_effect=fake_optimize
        ):
            speeds, objective = scenarios_module._optimize_route_progress(
                config,
                route_distance_m=80.0,
                max_steps=4,
                theta_fn=_zeros,
                ghi_fn=_zeros,
                params=params,
                clock_start_s=9 * 3600.0,
                optimization_method="SLSQP",
                iter_log_fn=lambda _message: None,
            )

        np.testing.assert_allclose(speeds, 2.0)
        self.assertEqual(objective, -80.0)
        self.assertEqual(captured[0].max_distance, 80.0)
        self.assertIsNone(captured[0].target_distance)
        self.assertEqual(captured[0].initial_soc_J, 630.0)

    def test_numerical_method_can_recover_an_earlier_constant_infeasible_horizon(self):
        scenarios_module._require_optimizer()
        messages = []
        optimized_horizons = []
        config = SimConfig(
            dt=10.0,
            integration_dt=10.0,
            vmin=1.0,
            vmax=3.0,
            min_soc=0.5,
            max_iter=20,
            driving_start_time="09:00",
        )
        params = VehicleParams(bat_max_energy=100.0)

        def fake_simulate(speeds, dt, d0, *args, **kwargs):
            del args, kwargs
            speeds = np.asarray(speeds, dtype=float)
            distance = d0 + np.sum(speeds) * dt
            if len(speeds) == 3 and np.ptp(speeds) < 1.0e-12:
                raw_energy = np.asarray([100.0, 80.0, 60.0, 40.0])
            else:
                raw_energy = np.linspace(100.0, 60.0, len(speeds) + 1)
            return SimResult(
                final_distance_m=float(distance),
                final_soc_J=float(raw_energy[-1]),
                traces={
                    "Ebat_raw_J": raw_energy,
                    "time_s": np.arange(len(speeds) + 1, dtype=float) * dt,
                },
            )

        def fake_optimize(cfg, *args, **kwargs):
            del args, kwargs
            optimized_horizons.append(cfg.horizon)
            return np.asarray([3.0, 3.0, 1.5]), -75.0

        with (
            patch.object(scenarios_module, "simulate", side_effect=fake_simulate),
            patch.object(
                scenarios_module, "optimize_velocity", side_effect=fake_optimize
            ),
        ):
            speeds, _ = _find_route_completion_profile(
                config=config,
                route_distance_m=75.0,
                driving_window_s=40.0,
                theta_fn=_zeros,
                ghi_fn=_zeros,
                params=params,
                log=messages.append,
                iter_log_fn=messages.append,
                optimization_method="SLSQP",
            )

        np.testing.assert_allclose(speeds, [3.0, 3.0, 1.5])
        self.assertEqual(optimized_horizons, [30.0])
        self.assertTrue(
            any("Selected earlier optimized 3-step" in msg for msg in messages)
        )


if __name__ == "__main__":
    unittest.main()
