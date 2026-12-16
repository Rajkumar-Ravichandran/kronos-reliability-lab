import math

import pytest

from kronos_lab.kronos_adapter import load_kronos, validate_close_forecasts


def test_checkpoint_source_is_explicit_and_validated(tmp_path):
    with pytest.raises(FileNotFoundError, match="No official Kronos source"):
        load_kronos(
            upstream_dir=tmp_path,
            model_id="NeoQuasar/Kronos-mini",
            model_revision="fixed-revision",
            tokenizer_id="NeoQuasar/Kronos-Tokenizer-2k",
            tokenizer_revision="fixed-tokenizer-revision",
            device="cpu",
        )


def test_model_close_outputs_require_expected_shape_and_valid_prices():
    assert validate_close_forecasts([1, 2], 2) == [1.0, 2.0]
    with pytest.raises(ValueError, match="Expected 2"):
        validate_close_forecasts([1], 2)
    for invalid in (0.0, -1.0, math.inf, math.nan):
        with pytest.raises(ValueError, match="invalid close"):
            validate_close_forecasts([1.0, invalid], 2)
