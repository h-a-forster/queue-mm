# Backlog

## In progress

## Waiting on me

## Decided
- 2026-12-18: Keep `queue-mm` strictly local and private; use exact integer-tick FIFO queue tracking (`q_ahead`/`q_behind`) with exact `< 1e-12` P&L & markout conservation across all paths.
- 2026-12-18: Hardened engine to strict 1-tick target spread, exact Hypergeometric background cancellations, uniform public `weight=1.0` Hawkes tape updates, causal jump wakeups, exact CRN sub-streams, full cancel-count reporting, and strictly nested OBI/Hawkes/Queue policy ablations.
- 2026-12-18: Hardened Hawkes MLE & Exp 5/6 statistical invariants: fixed simultaneous-timestamp (`dt == 0`) strict predictability (`t_j < t_k`), box-projected BFGS convergence, true per-side Type-I refractory coalescence with exact dead-time-adjusted MLE/compensator and `t_0 = 0` anchor exclusion (10 ms BTC-PERP waves passing total, buy, and sell `Exp(1)` KS tests), cross-regime CRN (`rng_jumps`/`rng_lp`), and Exp 6 path-clustered delta-method ratio 95% CIs (`109,393` fills).

## Proposed
- Extend simulator to multi-level staggered quoting (quoting 2–3 levels deep simultaneously) and partial cancel-down size modifications.
- Extend Hawkes calibration to two-exponential / power-law kernels to jointly capture sub-millisecond race bursts and 30-second long-memory Fano overdispersion.
