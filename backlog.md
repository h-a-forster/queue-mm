# Backlog

## In progress

## Waiting on me

## Decided
- 2026-12-18: Keep `queue-mm` strictly local and private; use exact integer-tick FIFO queue tracking (`q_ahead`/`q_behind`) with exact `< 1e-12` P&L & markout conservation across all paths.
- 2026-12-18: Hardened engine to strict 1-tick target spread, exact Hypergeometric background cancellations, uniform public `weight=1.0` Hawkes tape updates, causal jump wakeups, exact CRN sub-streams, full cancel-count reporting, and strictly nested OBI/Hawkes/Queue policy ablations.
- 2026-12-18: Added real public Deribit `BTC-PERPETUAL` exact $O(N)$ bivariate Hawkes MLE calibration + Exp 5 replay (`src/queue_mm/calibrate.py`, `data/deribit_btc_perp_calibration.json`) and per-fill queue-position/quote-age toxicity paradox diagnostics + Exp 6 (`110,043` fills across 400 CRN paths) with 300 DPI figures (`fig5`, `fig6`) and regression tests.

## Proposed
- Extend simulator to multi-level staggered quoting (quoting 2–3 levels deep simultaneously) and partial cancel-down size modifications.
- Extend Hawkes calibration to two-exponential / power-law kernels to jointly capture sub-millisecond race bursts and 30-second long-memory Fano overdispersion.
