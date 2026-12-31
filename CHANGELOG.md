# Changelog

## 2026-12-21

- Added a regression test that verifies the Kronos model and tokenizer enter evaluation mode before predictor construction. This protects the adapter from dependency-version defaults described in upstream issue #415.
- Documented the separate upstream rotary-position report in issue #423 and clarified that this benchmark does not patch upstream model internals or evaluate individual sampled forecast paths.
