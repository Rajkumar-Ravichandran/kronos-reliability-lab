# Changelog

## 2027-01-02

- Record a custom HAR training window in the correct protocol field so the run hash matches the estimator actually used. Reject non-integer and too-small window values.

## 2026-12-31

- Added a regression test that verifies the Kronos model and tokenizer enter evaluation mode before predictor construction. This protects the adapter from dependency-version defaults described in upstream issue #415.
- Documented the separate upstream rotary-position report in issue #423 and clarified that this benchmark does not patch upstream model internals or evaluate individual sampled forecast paths.
