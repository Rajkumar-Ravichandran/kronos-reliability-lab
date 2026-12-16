# Kronos Reliability Lab

An offline audit bench for financial time-series models. It generates OHLCV paths with controlled dynamics, compares the released Kronos-mini model with simple forecasts, tests price transformations, and reports uncertainty across independent paths.

This is a model reliability study. It does not provide investment advice or claim that synthetic results predict market performance.

## Run the offline baseline benchmark

Python 3.12 or later is required.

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

## What the benchmark tests

- Six controlled processes, including zero drift, positive and negative drift, an already-observed volatility shift, a volatility change beginning at the first forecast candle, and unit-variance Student-t shocks with three degrees of freedom.
- 20 independent paths per process with fixed seeds.
- Zero-return and context-drift forecasts.
- Mean absolute cumulative log-return error across the 16-step horizon, close-level percentage error, step-direction accuracy, and forecast drift bias.
- 95% path bootstrap intervals and paired error differences.
- Forecast sensitivity to multiplicative scale and additive price shifts.
- OHLCV validity, deterministic generation, finite values, and metric input checks.

The protocol hash identifies the scenarios, sample counts, horizons, sampling settings, bootstrap seed, and bootstrap count. Each result records checkpoint revisions, upstream source commit, environment, and hashes of the implementation files. The model check uses five paths per scenario. The 20 paths in each scenario and five paths in each transformation check are small diagnostic samples. They do not support broad claims about model reliability.

## Research context

The Kronos paper evaluates price, return, volatility, generated-candle, and investment-simulation tasks. It compares against 25 baselines and uses held-out real financial datasets. This project asks a narrower complementary question. It tests whether a released checkpoint behaves sensibly on known synthetic processes and whether simple baselines can match it under those controls. Synthetic scores do not reproduce or challenge the paper's market-data results.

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
- [Official Kronos source](https://github.com/shiyu-coder/Kronos), pinned to commit `67b630e67f6a18c9e9be918d9b4337c960db1e9a` for the reference run.
- [Kronos-mini model card](https://huggingface.co/NeoQuasar/Kronos-mini) and [2k tokenizer model card](https://huggingface.co/NeoQuasar/Kronos-Tokenizer-2k). Both list MIT licensing. The reference artifact records exact checkpoint revisions.

## Limits

Synthetic tests diagnose model behavior under known processes. They do not establish real-market accuracy or profitability. The bootstrap resamples independent generated paths. It does not address dependence in historical market observations. Each synthetic candle opens at the previous close. Its high-low spread and volume are generated independently. These stylized processes do not capture market microstructure, gaps, or realistic links between volume and volatility. One stochastic model sample setting does not cover every reasonable inference configuration.

See [PLAN.md](PLAN.md) for the frozen protocol and release criteria.
