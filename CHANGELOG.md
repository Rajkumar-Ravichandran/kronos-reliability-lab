# Changelog

## 2027-01-02

- Score Chronos-3 Tiny's q0.1, q0.5, and q0.9 outputs with path-level pinball loss, 80% interval coverage and width, and quantile-crossing counts. Add deterministic path-bootstrap intervals, a rendered report, and the pinned CPU reference JSON and HTML artifacts.
- Add an optional Chronos-3 Tiny benchmark on the frozen synthetic paths. Keep its forecast records and paired comparisons separate from Kronos, pin the model revision, and report the package and device. The baseline run does not use Chronos-3 text steering or claim real-market performance.
- Record a custom HAR training window in the correct protocol field so the run hash matches the estimator actually used. Reject non-integer and too-small window values.

## 2026-12-31

- Added a regression test that verifies the Kronos model and tokenizer enter evaluation mode before predictor construction. This protects the adapter from dependency-version defaults described in upstream issue #415.
- Documented the separate upstream rotary-position report in issue #423 and clarified that this benchmark does not patch upstream model internals or evaluate individual sampled forecast paths.
