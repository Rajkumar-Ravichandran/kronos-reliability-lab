# Historical OHLCV track

## Research question

On a fixed public sample of U.S. equity daily candles, how does a pinned Kronos-mini checkpoint compare with zero-return and context-drift forecasts at quarterly rolling origins? This is a historical forecast diagnostic. It is not a test of investment value or proof that the model did not see the data during pretraining.

## Dataset and handling

- Use the 20 equity CSVs from the Zenodo deposit `10.5281/zenodo.20192822`. Exclude VIX from the default equity panel.
- Do not commit or redistribute the downloaded CSV files. Record the DOI, input-panel SHA-256, selected tickers, shared-session count, date coverage, and loader version in each result. The source archive SHA-256 is `214fa7d92464cf657d30a0df7c5e5a40eb334db20f73db0b90d80ce717a11180`.
- Attribute the dataset in the README and HTML report. Preserve the source dataset's license and provenance statements.
- Use `Close` for both model input and target. Do not use `Adj Close` because OHLC columns are not dividend adjusted in the same way.
- Do not fill missing sessions. Reject duplicate dates, invalid OHLC, non-finite values, and incomplete forecast windows.
- Label the 2017–2025 range as a historical evaluation period. Kronos pretraining dates are not disclosed, so possible pretraining overlap remains unknown.

## Frozen protocol

- Assets are the equity tickers in the deposit, sorted by ticker. A ticker contributes only when it has a full context and forecast window.
- The evaluation starts in 2017 Q1 and ends at the last complete quarterly origin before the data end date.
- The origin is the first available trading session on or after each calendar-quarter start.
- The context contains 90 trading sessions, including the origin close. The target contains the next 10 sessions.
- Forecast origins are quarterly, so target windows do not overlap within a ticker.
- Compare last-close (zero return), mean log-return drift, and Kronos-mini with the frozen model and tokenizer revisions.
- Use the same assets, origins, target closes, and forecast horizon for every model in each paired comparison.
- Primary metric is mean absolute cumulative log-return error across the 10-step horizon. Secondary metrics are close-level APE, step-direction accuracy, and forecast drift bias.
- Aggregate each model's metric across assets within each quarter. Compare models with paired quarter-level differences.
- Report a moving-block bootstrap interval over chronological quarterly aggregates, using a four-quarter block and a fixed seed. Treat the interval as exploratory because the test period has few blocks.
- Save local per-case scores and forecasts for audit. Do not commit market-price rows or per-case price forecasts. Publish only aggregate metrics, provenance, and the report.

## Scope limits

- The 20-asset set is selected by the dataset authors and is not a point-in-time market universe. Results do not generalize to all stocks.
- The source data ends in March 2025. The model's pretraining cutoff is unknown. Do not call this a post-training or contamination-free test.
- Close prices omit dividends. There is no portfolio simulation, trading strategy, profitability claim, or advice.
- Quarterly origins provide a small number of time clusters. Show per-asset and per-quarter results. Do not treat every asset-quarter pair as independent.
- Keep the existing synthetic benchmark unchanged. It tests controlled processes and has different limits.

## Separate daily volatility-proxy task

- Keep the quarterly multi-session price forecast protocol and its result hash unchanged.
- At each first shared session of a calendar quarter, forecast the absolute simple close-to-close return for the next shared session.
- Compare a trailing 22-session mean, persistence, an OLS HAR absolute-return model, and the first close-derived Kronos estimate when available.
- Build HAR features from the absolute-return value at the previous session, the previous five-session mean, and the previous 22-session mean. Fit on up to 252 earlier target observations only. Do not use the next-session close in features or model fitting.
- Report MAE, RMSE, and QLIKE on squared absolute-return proxies. Apply a fixed 1e-12 floor to the realized and forecast variance inputs to QLIKE.
- Give each quarter equal weight in the overall aggregate. Report model coverage and HAR fallback counts.
- Hash this task protocol separately. Include the implementation in the implementation hash.
- Call this a daily volatility proxy. The input data has daily closes, not intraday observations needed for realized volatility.
- Do not claim to reproduce published results on thousands of stocks, or to estimate calibrated risk distributions from Kronos's averaged sampled paths.

## Local reference run

- Baseline-only run: 20 tickers, 4,285 shared sessions, 660 asset-quarter cases, and 33 quarter clusters from 2017 Q1 through 2025 Q1.
- Pinned Kronos-mini run: four tickers (BA, CAT, CRM, CVX), 132 asset-quarter cases, and 33 quarter clusters. It ran on CPU with zero model failures.
- Primary error was 0.03489 for Kronos, 0.03351 for context drift, and 0.03215 for zero return. Kronos minus zero-return error was 0.00274, with an exploratory 95% moving-block interval of [0.00039, 0.00522]. The result disfavors Kronos on this small subset and does not support a trading claim.
- Full pinned Kronos-mini run: 20 tickers, 660 asset-quarter cases, and 33 quarter clusters. It ran on CPU with zero model failures.
- Full-panel primary error was 0.02796 for Kronos, 0.02715 for context drift, and 0.02643 for zero return. Kronos minus zero-return error was 0.00153, with an exploratory 95% moving-block interval of [0.00043, 0.00266]. The interval is above zero on this panel, which indicates higher Kronos forecast error than zero-return for this protocol. It does not support a trading claim.
- The full run outputs are local, ignored artifacts and include price-level cases. The four-ticker run is retained only as an implementation smoke check and is not needed for interpretation.

## Tests and release checks

- Validate CSV schema, duplicate and unordered dates, invalid numbers, OHLC consistency, and missing rows.
- Test quarter-origin selection, context/target boundaries, and no overlap.
- Mutate all values after a forecast origin and prove that its model input and baseline forecasts do not change.
- Test moving-block bootstrap determinism and reject invalid block sizes or inputs.
- Test paired comparisons on identical asset-quarter keys and test behavior when model forecasts fail.
- Run a baseline-only real-data pass offline from a previously downloaded dataset.
- Run the pinned local model explicitly, capture the exact model, tokenizer, upstream source, device, versions, data fingerprint, and protocol hash.
- Render and inspect the HTML report. Keep downloads, model weights, results, and generated data outside version control.
