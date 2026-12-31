import math
import sys
from types import SimpleNamespace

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


def test_loader_sets_model_and_tokenizer_to_eval_before_predictor_creation(tmp_path, monkeypatch):
    model_dir = tmp_path / "upstream"
    model_dir.mkdir()
    (model_dir / "model").mkdir()
    (model_dir / "model" / "kronos.py").write_text("# test fixture\n")
    calls = []

    class Component:
        @classmethod
        def from_pretrained(cls, model_id, revision):
            calls.append(("load", cls.__name__, model_id, revision))
            return cls()

        def eval(self):
            calls.append(("eval", type(self).__name__))
            return self

    class Kronos(Component):
        pass

    class KronosTokenizer(Component):
        pass

    class KronosPredictor:
        def __init__(self, model, tokenizer, *, device, max_context):
            assert ("eval", "Kronos") in calls
            assert ("eval", "KronosTokenizer") in calls
            calls.append(("predictor", device, max_context))

    monkeypatch.setitem(
        sys.modules,
        "model",
        SimpleNamespace(Kronos=Kronos, KronosTokenizer=KronosTokenizer, KronosPredictor=KronosPredictor),
    )
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(__version__="fixture"))

    forecaster = load_kronos(
        upstream_dir=model_dir,
        model_id="fixture/model",
        model_revision="model-sha",
        tokenizer_id="fixture/tokenizer",
        tokenizer_revision="tokenizer-sha",
        device="cpu",
    )

    assert forecaster.device == "cpu"
    assert calls[-1] == ("predictor", "cpu", 2048)
    assert calls.index(("eval", "Kronos")) < calls.index(("predictor", "cpu", 2048))
    assert calls.index(("eval", "KronosTokenizer")) < calls.index(("predictor", "cpu", 2048))
