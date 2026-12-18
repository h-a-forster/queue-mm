# Backlog

## In progress

## Waiting on me

## Decided
- 2026-12-18: Keep `queue-mm` strictly local and private; use exact integer-tick FIFO queue tracking (`q_ahead`/`q_behind`) with exact `< 1e-12` P&L & markout conservation across all paths.
- 2026-12-18: Hardened engine to strict 1-tick target spread, exact Hypergeometric background cancellations, uniform public `weight=1.0` Hawkes tape updates, causal jump wakeups, exact CRN sub-streams, full cancel-count reporting, and strictly nested OBI/Hawkes/Queue policy ablations.

## Proposed
- Extend simulator to multi-level staggered quoting (quoting 2–3 levels deep simultaneously) and partial cancel-down size modifications.
- Calibrate bivariate Hawkes kernels and queue-depletion rates directly against public exchange ITCH/L3 replay data.
