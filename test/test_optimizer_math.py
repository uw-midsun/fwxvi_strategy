import math
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from simulation.optimizer import (
    OPTIMIZATION_METHODS,
    OptimizationInfeasibleError,
    OptimizeConfig,
    _ProfileEvaluator,
    _is_feasible,
    _project_speeds_to_target,
    canonical_optimization_method,
    objective,
    optimize_velocity,
    validate_optimize_config,
)
from simulation.simulation import SimResult, VehicleParams, simulate


def _zeros(values, *args):
    del args
    return np.zeros_like(np.asarray(values, dtype=float))


class OptimizerMathTests(unittest.TestCase):
    def setUp(self):
        self.params = VehicleParams(
            bat_max_energy=1.0e12,
            solar_area=0.0,
            aux_power_W=0.0,
        )

    def test_supported_method_aliases_are_normalized_and_unknown_is_rejected(self):
        self.assertEqual(
            canonical_optimization_method("Differential Evolution"),
            "differential_evolution",
        )
        self.assertEqual(canonical_optimization_method("grid"), "exhaustive")
        self.assertIn("COBYLA", OPTIMIZATION_METHODS)
        with self.assertRaisesRegex(ValueError, "Unsupported optimization method"):
            canonical_optimization_method("secret solver")

    def test_config_requires_an_exact_horizon_and_reachable_target(self):
        with self.assertRaisesRegex(ValueError, "integer multiple"):
            validate_optimize_config(
                OptimizeConfig(dt=3.0, horizon=10.0), self.params
            )

        with self.assertRaisesRegex(ValueError, "unreachable"):
            validate_optimize_config(
                OptimizeConfig(
                    dt=10.0,
                    horizon=20.0,
                    vmin=1.0,
                    vmax=2.0,
                    target_distance=100.0,
                ),
                self.params,
            )

    def test_target_cannot_use_distance_tolerance_above_physical_maximum(self):
        cfg = OptimizeConfig(
            dt=10.0,
            horizon=20.0,
            d0=100.0,
            vmin=1.0,
            vmax=2.0,
            target_distance=140.5,
            distance_tolerance_m=1.0,
        )

        with self.assertRaisesRegex(ValueError, "unreachable"):
            validate_optimize_config(cfg, self.params)

    def test_target_reach_and_postcheck_share_scaled_numerical_tolerance(self):
        cfg = OptimizeConfig(
            dt=10.0,
            horizon=20.0,
            d0=100.0,
            vmin=1.0,
            vmax=2.0,
            min_soc=0.0,
            target_distance=140.0 + 5.0e-6,
            distance_tolerance_m=100.0,
            solver_tolerance=1.0e-7,
        )

        validate_optimize_config(cfg, self.params)
        evaluation = _ProfileEvaluator(cfg, _zeros, _zeros, self.params).evaluate(
            np.asarray([2.0, 2.0])
        )
        self.assertTrue(_is_feasible(evaluation, cfg))

        unreachable = OptimizeConfig(
            dt=cfg.dt,
            horizon=cfg.horizon,
            d0=cfg.d0,
            vmin=cfg.vmin,
            vmax=cfg.vmax,
            target_distance=140.0 + 2.0e-5,
            distance_tolerance_m=cfg.distance_tolerance_m,
            solver_tolerance=cfg.solver_tolerance,
        )
        with self.assertRaisesRegex(ValueError, "unreachable"):
            validate_optimize_config(unreachable, self.params)

    def test_distance_objective_matches_distance_and_soc_tiebreak_math(self):
        cfg = OptimizeConfig(
            dt=10.0,
            horizon=20.0,
            vmin=1.0,
            vmax=2.0,
            min_soc=0.0,
            soc_objective_weight=7.0,
        )
        speeds = np.asarray([1.0, 2.0])
        result = simulate(speeds, cfg.dt, cfg.d0, _zeros, _zeros, self.params)
        expected = -result.final_distance_m - 7.0 * (
            result.final_soc_J / self.params.bat_max_energy
        )

        actual = objective(
            speeds,
            cfg.dt,
            cfg.d0,
            _zeros,
            _zeros,
            self.params,
            cfg,
        )

        self.assertAlmostEqual(actual, expected)

    def test_target_objective_maximizes_final_energy_in_watt_hours(self):
        cfg = OptimizeConfig(
            dt=10.0,
            horizon=20.0,
            vmin=1.0,
            vmax=3.0,
            min_soc=0.0,
            target_distance=40.0,
        )
        speeds = np.asarray([1.5, 2.5])
        result = simulate(speeds, cfg.dt, cfg.d0, _zeros, _zeros, self.params)

        actual = objective(
            speeds,
            cfg.dt,
            cfg.d0,
            _zeros,
            _zeros,
            self.params,
            cfg,
        )

        self.assertAlmostEqual(actual, -result.final_soc_J / 3600.0)

    def test_global_solver_projection_preserves_bounds_and_target_distance(self):
        cfg = OptimizeConfig(
            dt=10.0,
            horizon=30.0,
            d0=100.0,
            vmin=1.0,
            vmax=3.0,
            min_soc=0.0,
            target_distance=160.0,
        )

        projected = _project_speeds_to_target(
            np.asarray([1.0, 1.25, 3.0]), cfg
        )

        self.assertTrue(np.all(projected >= cfg.vmin))
        self.assertTrue(np.all(projected <= cfg.vmax))
        self.assertAlmostEqual(cfg.d0 + np.sum(projected) * cfg.dt, 160.0)

    def test_objective_has_no_discontinuous_infeasibility_penalty(self):
        params = VehicleParams(
            bat_max_energy=100.0,
            solar_area=0.0,
            aux_power_W=1000.0,
        )
        cfg = OptimizeConfig(
            dt=10.0,
            horizon=10.0,
            vmin=1.0,
            vmax=2.0,
            min_soc=0.9,
        )

        value = objective(
            np.asarray([1.0]),
            cfg.dt,
            cfg.d0,
            _zeros,
            _zeros,
            params,
            cfg,
        )

        self.assertTrue(math.isfinite(value))
        self.assertLess(abs(value), 1.0e12)

    def test_feasibility_checks_minimum_soc_not_only_final_soc(self):
        params = VehicleParams(bat_max_energy=100.0)
        cfg = OptimizeConfig(
            dt=10.0,
            horizon=20.0,
            vmin=1.0,
            vmax=2.0,
            min_soc=0.5,
        )
        fake_result = SimResult(
            final_distance_m=20.0,
            final_soc_J=80.0,
            traces={"Ebat_raw_J": np.asarray([100.0, 40.0, 80.0])},
        )
        with patch("simulation.optimizer.simulate", return_value=fake_result):
            evaluation = _ProfileEvaluator(cfg, _zeros, _zeros, params).evaluate(
                np.asarray([1.0, 1.0])
            )

        self.assertFalse(_is_feasible(evaluation, cfg))
        self.assertEqual(evaluation.min_soc_margin_J, -10.0)

    def test_slsqp_target_seed_subtracts_starting_distance(self):
        captured = {}

        def fake_minimize(fun, x0, **kwargs):
            captured.update(kwargs)
            captured["x0"] = np.asarray(x0).copy()
            fun(x0)
            for constraint in kwargs["constraints"]:
                self.assertTrue(np.all(np.asarray(constraint["fun"](x0)) >= 0.0))
            kwargs["callback"](x0)
            return SimpleNamespace(
                x=np.asarray(x0),
                success=True,
                message="ok",
            )

        cfg = OptimizeConfig(
            dt=10.0,
            horizon=20.0,
            d0=100.0,
            vmin=1.0,
            vmax=3.0,
            min_soc=0.0,
            target_distance=140.0,
            method="SLSQP",
            max_iter=4,
        )
        with patch(
            "simulation.optimizer._import_scipy_optimizers",
            return_value=(fake_minimize, object()),
        ):
            speeds, _ = optimize_velocity(
                cfg, _zeros, _zeros, self.params, iter_log_fn=lambda message: None
            )

        self.assertEqual(captured["method"], "SLSQP")
        self.assertEqual(captured["bounds"], [(1.0, 3.0), (1.0, 3.0)])
        np.testing.assert_allclose(captured["x0"], [2.0, 2.0])
        np.testing.assert_allclose(speeds, [2.0, 2.0])

    def test_cobyla_uses_explicit_inequality_speed_bounds(self):
        captured = {}

        def fake_minimize(fun, x0, **kwargs):
            captured.update(kwargs)
            fun(x0)
            kwargs["callback"](x0)
            return SimpleNamespace(x=np.asarray(x0), success=True, message="ok")

        cfg = OptimizeConfig(
            dt=10.0,
            horizon=20.0,
            vmin=1.0,
            vmax=3.0,
            min_soc=0.0,
            method="COBYLA",
            max_iter=4,
        )
        with patch(
            "simulation.optimizer._import_scipy_optimizers",
            return_value=(fake_minimize, object()),
        ):
            optimize_velocity(
                cfg, _zeros, _zeros, self.params, iter_log_fn=lambda message: None
            )

        self.assertIsNone(captured["bounds"])
        self.assertTrue(captured["constraints"])
        self.assertTrue(
            all(constraint["type"] == "ineq" for constraint in captured["constraints"])
        )
        speed_constraint = captured["constraints"][-1]["fun"](
            np.asarray([1.0, 3.0])
        )
        self.assertTrue(np.all(speed_constraint >= 0.0))

    def test_differential_evolution_is_seeded_and_iteration_capped(self):
        captured = {}

        def fake_de(fun, bounds, **kwargs):
            captured["bounds"] = bounds
            captured.update(kwargs)
            candidate = np.full(len(bounds), 2.0)
            fun(candidate)
            kwargs["callback"](candidate, 0.5)
            return SimpleNamespace(x=candidate, success=True, message="ok")

        cfg = OptimizeConfig(
            dt=10.0,
            horizon=20.0,
            vmin=1.0,
            vmax=3.0,
            min_soc=0.0,
            method="de",
            max_iter=50,
            global_max_iter=3,
            population_size=4,
            random_seed=42,
        )
        with patch(
            "simulation.optimizer._import_scipy_optimizers",
            return_value=(object(), fake_de),
        ):
            optimize_velocity(
                cfg, _zeros, _zeros, self.params, iter_log_fn=lambda message: None
            )

        self.assertEqual(captured["maxiter"], 3)
        self.assertEqual(captured["popsize"], 4)
        self.assertEqual(captured["seed"], 42)
        self.assertEqual(captured["workers"], 1)
        self.assertFalse(captured["polish"])

    def test_global_solver_retains_feasible_population_members(self):
        def fake_de(fun, bounds, **kwargs):
            best_physical = np.full(len(bounds), 3.0)
            reported = np.full(len(bounds), 2.0)
            fun(best_physical)
            kwargs["callback"](reported, 0.5)
            return SimpleNamespace(x=reported, success=True, message="ok")

        cfg = OptimizeConfig(
            dt=10.0,
            horizon=20.0,
            vmin=1.0,
            vmax=3.0,
            min_soc=0.0,
            method="differential_evolution",
            max_iter=2,
            global_max_iter=2,
            population_size=2,
            soc_objective_weight=0.0,
        )
        with patch(
            "simulation.optimizer._import_scipy_optimizers",
            return_value=(object(), fake_de),
        ):
            speeds, _ = optimize_velocity(
                cfg, _zeros, _zeros, self.params, iter_log_fn=lambda message: None
            )

        np.testing.assert_allclose(speeds, [3.0, 3.0])

    def test_exhaustive_search_never_truncates_the_horizon(self):
        cfg = OptimizeConfig(
            dt=1.0,
            horizon=11.0,
            vmin=1.0,
            vmax=2.0,
            min_soc=0.0,
            method="exhaustive",
            exhaustive_grid_size=4,
            exhaustive_max_profiles=100,
        )
        with self.assertRaisesRegex(ValueError, "would evaluate"):
            optimize_velocity(
                cfg, _zeros, _zeros, self.params, iter_log_fn=lambda message: None
            )

    def test_exhaustive_search_returns_full_length_best_profile(self):
        cfg = OptimizeConfig(
            dt=10.0,
            horizon=20.0,
            vmin=1.0,
            vmax=2.0,
            min_soc=0.0,
            method="exhaustive",
            exhaustive_grid_size=2,
            exhaustive_max_profiles=4,
        )

        speeds, value = optimize_velocity(
            cfg, _zeros, _zeros, self.params, iter_log_fn=lambda message: None
        )

        np.testing.assert_allclose(speeds, [2.0, 2.0])
        self.assertEqual(len(speeds), int(cfg.horizon / cfg.dt))
        self.assertLess(value, 0.0)

    def test_no_feasible_profile_raises_instead_of_returning_a_sentinel(self):
        params = VehicleParams(
            bat_max_energy=1_000.0,
            solar_area=0.0,
            aux_power_W=1_000.0,
        )
        cfg = OptimizeConfig(
            dt=10.0,
            horizon=10.0,
            vmin=1.0,
            vmax=2.0,
            min_soc=1.0,
            method="exhaustive",
            exhaustive_grid_size=2,
            exhaustive_max_profiles=2,
        )

        with self.assertRaisesRegex(
            OptimizationInfeasibleError, "no velocity profile satisfying"
        ):
            optimize_velocity(
                cfg, _zeros, _zeros, params, iter_log_fn=lambda message: None
            )

    def test_real_scipy_methods_improve_a_small_flat_distance_problem(self):
        try:
            from scipy.optimize import differential_evolution, minimize  # noqa: F401
        except Exception as exc:
            self.skipTest(f"compatible SciPy is unavailable: {exc}")

        outputs = {}
        for method in ("SLSQP", "COBYLA", "differential_evolution"):
            cfg = OptimizeConfig(
                dt=10.0,
                horizon=20.0,
                vmin=1.0,
                vmax=3.0,
                min_soc=0.0,
                method=method,
                max_iter=100,
                global_max_iter=10,
                population_size=4,
                random_seed=7,
                soc_objective_weight=0.0,
            )
            speeds, value = optimize_velocity(
                cfg, _zeros, _zeros, self.params, iter_log_fn=lambda message: None
            )
            outputs[method] = speeds
            self.assertEqual(len(speeds), 2)
            self.assertTrue(np.all(speeds >= cfg.vmin))
            self.assertTrue(np.all(speeds <= cfg.vmax))
            self.assertGreater(np.mean(speeds), cfg.vmin)
            self.assertLess(value, -cfg.vmin * cfg.horizon)

        repeated_cfg = OptimizeConfig(
            dt=10.0,
            horizon=20.0,
            vmin=1.0,
            vmax=3.0,
            min_soc=0.0,
            method="differential_evolution",
            max_iter=100,
            global_max_iter=10,
            population_size=4,
            random_seed=7,
            soc_objective_weight=0.0,
        )
        repeated, _ = optimize_velocity(
            repeated_cfg,
            _zeros,
            _zeros,
            self.params,
            iter_log_fn=lambda message: None,
        )
        np.testing.assert_array_equal(outputs["differential_evolution"], repeated)


if __name__ == "__main__":
    unittest.main()
