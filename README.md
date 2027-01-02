# Kronos Reliability Lab

An offline audit bench for financial time-series models. It generates OHLCV paths with controlled dynamics, compares the released Kronos-mini model with simple forecasts, tests price transformations, and reports uncertainty across independent paths.

This is a model reliability study. It does not provide investment advice or claim that synthetic results predict market performance.

## Historical OHLCV diagnostic

The project also supports a separate quarterly walk-forward evaluation on the fixed daily equity panel deposited at [Zenodo, DOI 10.5281/zenodo.20192822](https://doi.org/10.5281/zenodo.20192822). Download the dataset from its record and extract the per-ticker CSV files to a local folder. The loader reads local files only. It does not download data. It rejects invalid candles and dates, removes VIX from the default equity panel, and intersects dates across selected tickers without filling missing sessions. The source CSVs and generated per-case results are private local files and are excluded from Git.

Run the dependency-free baseline evaluation with Python 3.13 or later.

```bash
kronos-lab run-historical \
  --data-dir /path/to/daily_ohlcv \
  --out artifacts/historical-run
```

This compares zero-return and context-drift baselines at quarterly origins. Each forecast uses 90 shared sessions through the origin and predicts the next 10. The report gives equally weighted quarter aggregates, paired comparisons, and exploratory four-quarter moving-block intervals. The JSON contains detailed case-level scores and data fingerprints. Keep it local because it contains price-level case data.

The same run also evaluates a separate one-session volatility-proxy task. It compares a 22-session rolling mean, persistence, and an OLS HAR model with daily, weekly, and monthly absolute-return features. It measures MAE, RMSE, and QLIKE on squared absolute-return proxies. It derives a Kronos estimate from the first close in the existing forecast path when that forecast succeeds. This task uses close-to-close daily data. It does not use intraday realized volatility. Its protocol hash is separate from the price forecast protocol. The Kronos output is a sampled-path mean and is not a calibrated volatility distribution.

To run the pinned Kronos-mini checkpoint, install the optional model dependencies and clone the official source repository. The first model run may access the public Hugging Face checkpoint if it is not cached. It does not require an API key.

```bash
python -m pip install -e '.[kronos,test]'
git clone git@github.com:shiyu-coder/Kronos.git /path/to/Kronos
kronos-lab run-kronos-historical \
  --data-dir /path/to/daily_ohlcv \
  --upstream-dir /path/to/Kronos \
  --device auto \
  --out artifacts/historical-run-kronos
```

The dataset contains 20 selected equities, is not a point-in-time universe, and ends in March 2025. Kronos pretraining dates are unknown, so overlap is possible. Close prices omit dividends. Forecast accuracy does not establish profitability. See [`PLAN_HISTORICAL_TRACK.md`](PLAN_HISTORICAL_TRACK.md) for the frozen protocol, provenance, observed reference run and limits.

The volatility-proxy evaluation uses first-session quarterly origins and one-step targets. HAR features use only returns known at the origin. OLS fits on up to 252 prior observations. The fixed panel is small and selected by the dataset authors. Treat these results as a local diagnostic, not as a replication of large-panel studies or as evidence about future performance.

## Run the offline baseline benchmark

Python 3.13 or later is required.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[test]'
kronos-lab run-synthetic --out artifacts/local-run
```

The command writes `results.json` and a self-contained `report.html`. This run does not download weights or access a network.

## Run Kronos locally

This command downloads the public model and tokenizer from Hugging Face on the first run. The selected model cards list the MIT license. The project does not bundle or upload model weights.

```bash
git clone git@github.com:shiyu-coder/Kronos.git /path/to/Kronos
python -m pip install -e '.[kronos,test]'
kronos-lab run-kronos \
  --upstream-dir /path/to/Kronos \
  --device auto \
  --out artifacts/kronos-mini-run
```

The default model and tokenizer use pinned revisions. The run uses 96 hourly candles as context and forecasts 16 candles. It sets temperature to 0.6, top-p to 0.9, and averages 10 samples, in line with the paper's price-forecasting settings. It uses 120 independent synthetic paths, then runs separate scale and shift checks on 30 paths. This gives 480 forecast-step comparisons per transformation. The JSON file includes actual and predicted closes with path IDs and seeds, so readers can inspect every forecast. The result separates forecast failures from transformation-check failures. The program seeds each path forecast and records checkpoint revisions, the upstream source commit, platform and Python versions, an implementation hash, device, counts, failures, metrics, and the protocol hash.

`--device auto` selects Apple Metal when available. It selects CUDA next, then CPU. Set `--device mps`, `--device cuda:0`, or `--device cpu` to choose explicitly.

## Evaluate the latest Chronos model

Chronos-3 Tiny is an optional, Apache-2.0 time-series model with a 49.5 MB checkpoint. This
command evaluates its median forecast on the same 120 frozen synthetic paths and 30 price
transformation checks used by the Kronos run. It also scores the q0.1, q0.5, and q0.9 forecasts
with path-level pinball loss, nominal 80% interval coverage and width, and quantile-crossing counts.
The report includes deterministic bootstrap intervals across independent paths. It records the exact
checkpoint revision and package version, compares paired median errors with both simple forecasts,
and writes the same JSON and HTML artifacts. The current run does not use Chronos-3's optional text
steering or make claims about real-market performance.

```bash
python -m pip install -e '.[chronos3,test]'
kronos-lab run-chronos3 --device cpu --out artifacts/chronos3-tiny-run
```

The optional dependency is pinned to Chronos Forecasting 3.0.0. The command downloads the public
49.5 MB model checkpoint on first use. It does not need an API key. Use `--device cuda:0` when CUDA
is available. CPU is the default when `--device auto` is used.

The checked CPU reference artifact is available at
[`artifacts/chronos3-tiny-quantile-reference/report.html`](artifacts/chronos3-tiny-quantile-reference/report.html)
and
[`artifacts/chronos3-tiny-quantile-reference/results.json`](artifacts/chronos3-tiny-quantile-reference/results.json).
In this run, the q0.1–q0.9 interval covered 44.1% of the `volatility_shift_unseen` forecast points,
against the 80% nominal target. Each scenario has 20 independent paths. This shows a limit on this
synthetic stress case. It is not a real-market calibration estimate.

## What the benchmark tests

- Six controlled processes, including zero drift, positive and negative drift, an already-observed volatility shift, a volatility change beginning at the first forecast candle, and unit-variance Student-t shocks with three degrees of freedom.
- 20 independent paths per process with fixed seeds.
- Zero-return and context-drift forecasts.
- Mean absolute cumulative log-return error across the 16-step horizon, close-level percentage error, step-direction accuracy, and forecast drift bias.
- Secondary realized-variance error, computed as the absolute difference between actual and forecast horizon sums of squared close-to-close log returns. Paired path-bootstrap intervals compare this diagnostic across models.
- 95% path bootstrap intervals and paired error differences.
- Forecast sensitivity to multiplicative scale and additive price shifts.
- OHLCV validity, deterministic generation, finite values, and metric input checks.

The protocol hash identifies the scenarios, sample counts, horizons, sampling settings, bootstrap seed, and bootstrap count. Each result records checkpoint revisions, upstream source commit, environment, and hashes of the implementation files. The model check uses five paths per scenario. The 20 paths in each scenario and five paths in each transformation check are small diagnostic samples. They do not support broad claims about model reliability.

The realized-variance score is a secondary path-level diagnostic. It does not test whether Kronos's stochastic forecast distribution is calibrated. The Kronos adapter averages forecast samples before scoring. Chronos-3 quantile metrics are separate and use its q0.1, q0.5, and q0.9 output. Neither measure is a volatility-risk estimate.

## Research context

The Kronos paper evaluates price, return, volatility, generated-candle, and investment-simulation tasks. It compares against 25 baselines and uses held-out real financial datasets. This project asks a narrower complementary question. It tests whether a released checkpoint behaves sensibly on known synthetic processes and whether simple baselines can match it under those controls. Its added realized-variance error follows the paper's path-based idea, with a smaller, controlled sample and explicit limits. Synthetic scores do not reproduce or challenge the paper's market-data results.

## Reference result

The pinned Kronos-mini run used Apple Metal, Torch 2.3.1, 120 independent paths, and 10 averaged forecast samples per path. The metric is mean absolute cumulative log-return error across 16 forecast steps. Lower is better.

| Scenario | Kronos-mini | Context drift | Zero return |
| --- | ---: | ---: | ---: |
| Zero drift | 0.02126 | 0.02129 | 0.01995 |
| Positive drift | 0.02065 | 0.01977 | 0.02448 |
| Negative drift | 0.01941 | 0.01897 | 0.01761 |
| Observed volatility shift | 0.07750 | 0.07512 | 0.06858 |
| Unseen volatility shift | 0.05770 | 0.05812 | 0.05656 |
| Student-t shocks, df 3 | 0.02208 | 0.02109 | 0.02027 |

Kronos did not beat the context-drift baseline in any scenario at the 95% paired-interval level. The interval for Kronos minus context drift includes zero in all six scenarios. On the observed volatility-shift paths, Kronos had higher error than the zero-return forecast, with a paired 95% interval above zero. These are synthetic findings from 20 paths per scenario. They do not measure live-market performance.

The model scale check found a maximum relative-forecast difference of 0.000843 across 480 horizon points. The additive-shift stress check found a maximum difference of 0.01827 across 480 points. Each check uses five paths per scenario. The JSON artifact contains every actual and predicted close, path seed, score, paired interval, and run revision. See [`artifacts/kronos-mini-reference/report.html`](artifacts/kronos-mini-reference/report.html) and [`artifacts/kronos-mini-reference/results.json`](artifacts/kronos-mini-reference/results.json).

## References

- [Kronos paper](https://arxiv.org/abs/2508.02739). Our forecast sampling settings follow its reported price-forecast configuration. Its evaluation covers real held-out market data, many baselines, volatility forecasts, generated sequences, and a Qlib investment simulation.
- [Zhong, Fu, and Zhu (2026), “Foundation models do not beat simple volatility benchmarks”](https://doi.org/10.1016/j.frl.2026.110606). This study motivates the separate daily volatility-proxy task. It reports a much larger Chinese A-share panel and uses its own evaluation design. Our small U.S. equity diagnostic is not a replication.
- [Official Kronos source](https://github.com/shiyu-coder/Kronos), pinned to commit `67b630e67f6a18c9e9be918d9b4337c960db1e9a` for the reference run.
- [Kronos-mini model card](https://huggingface.co/NeoQuasar/Kronos-mini) and [2k tokenizer model card](https://huggingface.co/NeoQuasar/Kronos-Tokenizer-2k). Both list MIT licensing. The reference artifact records exact checkpoint revisions.
- [Historical OHLCV dataset](https://doi.org/10.5281/zenodo.20192822), used only for the local historical diagnostic. The dataset itself is not included in this repository.

## Limits

Synthetic tests diagnose model behavior under known processes. They do not establish real-market accuracy or profitability. The bootstrap resamples independent generated paths. It does not address dependence in historical market observations. Each synthetic candle opens at the previous close. Its high-low spread and volume are generated independently. These stylized processes do not capture market microstructure, gaps, or realistic links between volume and volatility. One stochastic model sample setting does not cover every reasonable inference configuration.

The adapter explicitly puts the loaded model and tokenizer in evaluation mode before it creates the predictor. This avoids reliance on version-specific defaults reported in [upstream issue #415](https://github.com/shiyu-coder/Kronos/issues/415). The benchmark does not patch upstream model internals. In particular, [upstream issue #423](https://github.com/shiyu-coder/Kronos/issues/423) reports a rotary-position difference in single-query inference. Treat results as an audit of the pinned implementation, including its known behavior, until upstream resolves or disproves that report. The Kronos adapter also receives the mean of sampled paths from the public predictor API; it does not score individual Kronos samples as a predictive distribution.

See [PLAN.md](PLAN.md) for the frozen protocol and release criteria.
