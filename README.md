# Kronos Reliability Lab

An offline audit bench for financial time-series models. It creates synthetic OHLCV paths with controlled dynamics, compares simple baselines, checks price transformations, and reports uncertainty across independent paths.

This is a model reliability study. It does not provide investment advice or claim that synthetic results predict market performance.

## Run the reproducible synthetic benchmark

Python 3.11 or later is required. The core uses only the Python standard library.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
kronos-lab run-synthetic --out artifacts/local-run
```

The command writes `results.json` and a self-contained `report.html`. Open the HTML file in a browser. The benchmark does not download model weights or access a network.

To run tests, install pytest and use `python -m pytest -p no:asyncio -q` if a globally installed `pytest-asyncio` plug-in causes a collection error. The plug-in is not needed by this project.

## What is tested

- Five generated regimes, including zero drift, positive and negative drift, a volatility shift, and heavy-tailed shocks.
- 20 independent paths per regime with a fixed seed.
- Zero-return and context-drift forecasts.
- Mean cumulative log-return error, close-level percentage error, direction at each horizon, and forecast drift bias.
- 95% bootstrap intervals across independent paths.
- Price-scale invariance and a separate additive-shift sensitivity check.
- OHLCV validity, deterministic generation, finite values, and metric input checks.

The protocol hash is in each result file. It identifies the fixed scenario set and sample sizes. It does not identify the code version or Python build, which are also recorded separately as the project matures.

## Kronos model status

The current artifact contains synthetic controls only. It does not contain Kronos forecasts. The local shell could not resolve the upstream host during this build, so no checkpoint was downloaded or tested. The model adapter remains planned. This explicit status avoids presenting baseline-only results as model evaluation.

The intended model evaluation will use an explicitly supplied local checkpoint and the upstream implementation. It will not require an API key. Model code, checkpoint terms, and model version must be verified before that evaluation. No weights are bundled.

## Limits

Synthetic tests diagnose model behavior under known processes. They do not establish real-market accuracy or profitability. The current bootstrap resamples independent generated paths. It does not address dependence in historical market observations.

See [PLAN.md](PLAN.md) for the frozen protocol and release criteria.
