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
    original_returns = [math.log(b.close / a.close) for a, b in zip(path, path[1:])]
    changed_returns = [math.log(b.close / a.close) for a, b in zip(changed, changed[1:])]
    assert changed_returns == pytest.approx(original_returns)


def test_transform_rejects_nonpositive_prices():
    path = generate_path(Scenario("x"), seed=9, length=4)
    with pytest.raises(ValueError):
        transform_prices(path, shift=-1000)
