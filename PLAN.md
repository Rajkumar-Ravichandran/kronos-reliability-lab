# Kronos Reliability Lab: Research and Build Plan

## Research question

Does a released, locally runnable Kronos checkpoint forecast synthetic OHLCV paths better than simple price and return baselines when the paths have controlled dynamics? Are its forecasts stable when the same path is expressed at a different price level or scale?

This is a model-audit project. It does not make trading recommendations or claim that synthetic results predict market performance.

## Why this is a meaningful implementation

Kronos is a fast-growing, finance-specific time-series model. A conventional benchmark can produce attractive aggregate scores while hiding dependence on price scale, drift, or path construction. This project adds controlled data-generating processes, metamorphic tests, baseline comparisons, and paired uncertainty estimates. The benchmark protocol is frozen before model evaluation.

## Scope

1. Generate deterministic OHLCV paths from independent seeds for driftless geometric random walks, positive and negative drift, volatility shifts, and heavy-tailed shocks.
2. Create chronological context and forecast windows per path. Keep all transformations local to each context.
3. Compare no-change, context-only drift, and optional autoregressive baselines against Kronos-mini or Kronos-small.
4. Report per-horizon return error, close-level error relative to a no-change forecast, directional accuracy as a secondary metric, and paired path-level bootstrap intervals.
5. Run metamorphic checks by shifting or scaling OHLC prices while preserving returns. Record forecast changes and distinguish expected representation effects from forecast quality.
6. Produce machine-readable JSON, a concise HTML report with visual explanations, and a run manifest with versions, seeds, protocol hash, checkpoint identifier, and explicit download state.
7. Keep core generation, baselines, scoring, report rendering, and tests offline. Loading Kronos weights requires an explicit command and may download public weights. Never require API keys.

## Data and leakage controls

- Synthetic paths are generated from documented equations with independent path seeds.
- The evaluation set is deterministic and separate from any tuning set.
- A forecast origin may use only candles at or before that origin.
- Any fitted transform or baseline uses only its context window.
- Tests mutate future targets and verify that context features and forecasts stay unchanged.
- Confidence intervals resample independent paths, not overlapping forecast windows.

## Metrics and interpretation

- Primary: mean absolute cumulative log-return error over each forecast horizon, compared with the zero-return baseline.
- Secondary: close-level absolute percentage error, directional accuracy, and forecast drift bias.
- Uncertainty: paired bootstrap interval over path-level metric differences.
- Metamorphic: maximum and median difference in relative-return forecasts after multiplicative scaling, plus a separate additive-translation sensitivity diagnostic.
- No single metric is treated as proof of profitability. Report sample counts and every baseline beside model scores.

## Test plan

- OHLCV schema, positive prices, finite values, increasing timestamps, and candle consistency.
- Seed reproducibility and scenario parameter validation.
- Chronological split and no-lookahead guarantees.
- Exact no-change and drift-baseline behavior on constructed examples.
- Metric edge cases, path-level aggregation, bootstrap reproducibility, and interval behavior.
- Metamorphic transformation correctness.
- Model adapter output shape, finite-value validation, and explicit checkpoint handling.
- Offline CLI and report generation without importing the model runtime or making network calls.
- Full deterministic synthetic benchmark smoke run and report artifact inspection.

## Release criteria

- Public documentation states limits, licensing, and no investment advice.
- Reproducible command creates JSON and HTML outputs from a clean environment.
- Unit and integration tests pass without model downloads.
- At least one explicitly invoked local checkpoint run is attempted. If the available host cannot load the checkpoint, record the exact blocker and keep model results clearly absent.
- No GitHub Actions workflows are added.
- Model code and weights are not redistributed unless their licenses permit it.

## Open implementation decision

Use the official Kronos implementation as the reference adapter. Verify the current repository and model-weight license before download or redistribution. Prefer the smallest public checkpoint that can run on the local host. Keep all dependency and checkpoint downloads opt-in.
