import numpy as np
import pytest
from lap_helpers import CAR, LAM

from fsgp.lap.convex import cvxpy_available, solve_convex
from fsgp.lap.dp import solve_lap
from fsgp.track import sinusoid

pytestmark = pytest.mark.skipif(not cvxpy_available(), reason="CVXPY is not installed")
NO_POWER_LIMITS = CAR.replace(drive_power_max_w=1e9, regen_power_max_w=1e9)


@pytest.fixture(scope="module")
def hills():
    return sinusoid(2000.0, 20.0)


def test_case12_cvxpy_cross_check(hills):
    dp = solve_lap(hills, NO_POWER_LIMITS, LAM)
    cvx = solve_convex(hills, NO_POWER_LIMITS, LAM)
    assert cvx.status.startswith("optimal")
    assert dp.cost_j >= cvx.cost_j * (1.0 - 1e-12)
    assert abs(dp.objective_energy_j - cvx.energy_j) <= 0.005 * cvx.energy_j
    assert abs(dp.lap_time_s - cvx.lap_time_s) <= 0.005 * cvx.lap_time_s
    rms = float(np.sqrt(np.mean((dp.speed_mps - cvx.speed_mps) ** 2)))
    assert rms < 0.2


def test_convex_rejects_unsupported_models(hills):
    with pytest.raises(ValueError):
        solve_convex(hills, CAR.replace(linear_drag_n_per_mps=1.0), LAM)
