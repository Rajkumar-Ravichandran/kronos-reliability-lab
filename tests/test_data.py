import itertools
import math

import pytest

from kronos_lab.data import Scenario, generate_path, transform_prices


def test_seed_reproduces_valid_candles():
    a = generate_path(Scenario("walk"), seed=41, length=20)
    assert a == generate_path(Scenario("walk"), seed=41, length=20)
    assert all(c.low <= min(c.open, c.close) <= max(c.open, c.close) <= c.high for c in a)


def test_invalid_path_inputs_fail():
    with pytest.raises(ValueError):
        generate_path(Scenario("x"), seed=1, length=1)
    with pytest.raises(ValueError):
        generate_path(Scenario("x", volatility=0), seed=1, length=3)


def test_price_transform_preserves_log_returns():
    path = generate_path(Scenario("x"), seed=9, length=12)
    changed = transform_prices(path, scale=2.5)
    original_returns = [math.log(b.close / a.close) for a, b in itertools.pairwise(path)]
    changed_returns = [math.log(b.close / a.close) for a, b in itertools.pairwise(changed)]
    assert changed_returns == pytest.approx(original_returns)


def test_transform_rejects_nonpositive_prices():
    path = generate_path(Scenario("x"), seed=9, length=4)
    with pytest.raises(ValueError):
        transform_prices(path, shift=-1000)


def test_nonfinite_scenario_parameters_fail_before_generation():
    with pytest.raises(ValueError):
        generate_path(Scenario("bad", volatility=float("nan")), seed=1, length=4)
    with pytest.raises(ValueError):
        generate_path(Scenario("bad", volatility_after=float("inf"), volatility_change_at=2), seed=1, length=4)
    with pytest.raises(ValueError):
        generate_path(Scenario("bad"), seed=1, length=3.5)


def test_student_t_process_is_repeatable_and_distinct():
    scenario = Scenario("student_t_df3", shock_distribution="student_t_df3")
    first = generate_path(scenario, seed=22, length=100)
    assert first == generate_path(scenario, seed=22, length=100)
    assert len({c.close for c in first}) == 100


def test_volatility_change_can_begin_at_forecast_origin():
    path = generate_path(
        Scenario("unseen", volatility_change_at=10, volatility_after=0.03),
        seed=5,
        length=20,
    )
    assert len(path) == 20
