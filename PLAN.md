# Kronos Reliability Lab: Research and Build Plan

## Research question

Does a released, locally runnable Kronos checkpoint forecast synthetic OHLCV paths better than simple price and return baselines when the paths have controlled dynamics? Are its forecasts stable when the same path is expressed at a different price level or scale?

This is a model-audit project. It does not make trading recommendations or claim that synthetic results predict market performance.

## Why this is a meaningful implementation

Kronos is a fast-growing, finance-specific time-series model. A conventional benchmark can produce attractive aggregate scores while hiding dependence on price scale, drift, or path construction. This project adds controlled data-generating processes, metamorphic tests, baseline comparisons, and paired uncertainty estimates. The benchmark protocol is frozen before model evaluation.

## Scope

1. Generate deterministic OHLCV paths from independent seeds for zero, positive, and negative drift, observed and unseen volatility shifts, and unit-variance Student-t shocks with three degrees of freedom.
2. Create chronological context and forecast windows per path. Keep all transformations local to each context.
3. Compare no-change and context-only drift baselines against Kronos-mini. Match the paper’s price-forecast settings at temperature 0.6, top-p 0.9, and 10 averaged samples.
4. Report mean absolute cumulative log-return error across the horizon, close-level absolute percentage error, adjacent-step direction accuracy as a secondary metric, and paired path-level bootstrap intervals. Exclude flat actual steps from direction accuracy and count forecast ties as incorrect.
5. Run metamorphic checks on five paths per scenario. Multiplicative scaling should preserve relative returns. Additive price translation is a separate stress test and does not preserve returns.
6. Produce machine-readable JSON with actual and predicted values for each path, a concise HTML report, and run provenance with versions, seeds, protocol hash, implementation hash, checkpoint revisions, source commit, and explicit download state.
7. Keep core generation, baselines, scoring, report rendering, and tests offline. The explicit model command downloads pinned public Kronos-mini and tokenizer revisions. Never require API keys.

## Data and leakage controls

- Synthetic paths are generated from documented equations with independent path seeds.
- The evaluation set is deterministic and separate from any tuning set.
- A forecast origin may use only candles at or before that origin.
- Any fitted transform or baseline uses only its context window.
- Tests mutate future targets and verify that context features and forecasts stay unchanged.
- Confidence intervals resample independent paths, not overlapping forecast windows. Pair model and baseline scores by path before resampling differences.

## Metrics and interpretation

- Primary: mean absolute error between actual and predicted cumulative log returns from the forecast origin, averaged over the full horizon.
- Secondary: close-level absolute percentage error, direction accuracy from adjacent returns, and forecast drift bias.
- Uncertainty: paired bootstrap interval over path-level metric differences.
- Metamorphic: relative-return forecast differences after scaling all prices by 3. Additive translation by 75 is a non-invariant stress test. Use five paths per scenario and report all path counts.
- No single metric is treated as proof of profitability. Report sample counts and every baseline beside model scores.

## Test plan

- OHLCV schema, positive prices, finite values, increasing timestamps, and candle consistency. Document that synthetic opens equal prior closes and that volume is independent of price and volatility.
- Seed reproducibility and scenario parameter validation.
- Chronological split and no-lookahead guarantees.
- Exact no-change and drift-baseline behavior on constructed examples.
- Metric edge cases, path-level aggregation, bootstrap reproducibility, and interval behavior.
- Metamorphic transformation correctness.
- Model adapter output shape, positive finite-value validation, isolated random seeds, and explicit checkpoint handling.
- Offline CLI and report generation without importing the model runtime or making network calls.
- Full deterministic synthetic benchmark smoke run and report artifact inspection.

## Release criteria

- Public documentation states limits, licensing, and no investment advice.
- Reproducible command creates JSON and HTML outputs from a clean environment.
- Unit and integration tests pass without model downloads.
- An explicitly invoked pinned local checkpoint run completes and saves inspectable per-path forecasts. The reference model cards and license terms are documented.
- No GitHub Actions workflows are added.
- Model code and weights are not redistributed unless their licenses permit it.

## Scope limits

These synthetic processes are controlled diagnostics. Opens equal prior closes. The high-low spread and volume are independent of price moves and each other. Results do not represent market microstructure. Each scenario has 20 paths, and the stability analysis uses five paths per scenario. Report these limits and avoid broad reliability claims.
