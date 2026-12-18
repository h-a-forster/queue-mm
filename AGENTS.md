# queue-mm

FIFO queue-priority limit-order-book market-making research engine.

## Verification

```powershell
.venv\Scripts\python.exe -m pytest
.venv\Scripts\ruff.exe check src tests scripts
```

## Key Invariants

- **Integer-tick FIFO book (`src/queue_mm/lob.py`)**: All price levels are exact integer ticks with a 1-tick target spread bracketing fair value (widening transiently to 2 ticks only within 0.10 ticks of an integer). Resting maker orders explicitly track `q_ahead` and `q_behind`. Background cancellations draw without replacement (exact Hypergeometric when `front_bias == 0`). Cancelling and re-quoting (even at the same price) resets the order to the back of the queue (`q_ahead = bg_qty(price)`, `q_behind = 0`).
- **Exact P&L conservation & fill diagnostics (`src/queue_mm/accounting.py`)**: For every simulated path and every markout horizon (`1s`, `5s`, `30s`), `gross_spread + adverse_selection(tau) + inventory_drift_mtm(tau) + net_fees == exact_total_pnl` within `1e-12`, with `terminal_mid = mid_price_at(..., horizon_T)` and both `cancel_replace_count` and pure `cancel_count` tracked. Enabling `record_fill_details=True` logs per-fill queue-position (`q_ahead_at_place`, `q_ahead_before_trade`), resting quote age, and public burst/OBI diagnostics without perturbing RNG streams or P&L.
- **Hawkes verification & real-tape MLE (`src/queue_mm/hawkes.py`, `src/queue_mm/calibrate.py`)**: Bivariate Ogata thinning simulator is verified against analytical stationary intensity `mu / (1 - rho)`, positive empirical trade-sign autocorrelation for `alpha_self > alpha_cross`, overdispersion (`Fano > 1`), and both total and per-side bivariate time-rescaling (`Exp(1)` compensator increments). `OnlineHawkesTracker` enforces non-decreasing timestamps. `calibrate.py` implements exact $O(N)$ strictly predictable (`t_j < t_k` tie-invariant) recursive log-likelihood & analytical-gradient box-projected BFGS MLE with exact Type-I per-side refractory dead-time censoring adjustment (`dead_time_s`), verified against independent naive $O(N^2)$, central finite differences, and synthetic parameter recovery, plus bounded public Deribit `BTC-PERPETUAL` capture.
- **Strict causality & exact CRN (`src/queue_mm/simulator.py`, `src/queue_mm/policies.py`)**: Quoting policies consume only public LOB state, public trade-tape-derived online Hawkes intensities (uniform `weight=1.0` for all aggressive prints, zero hidden toxicity labels), and their own fills/inventory — never latent fair value `V_t`, and never wake on unobservable latent jumps. Isolated RNG sub-streams (`rng_exog`, `rng_jumps`, `rng_lp`, `rng_diff`, `rng_book`) enforce exact Common Random Numbers across compared policies, latencies, and order-flow regimes.
- **Determinism (`scripts/run_experiments.py`)**: Every Monte Carlo experiment uses explicit `SeedSequence`-derived per-path seeds so results are bit-for-bit reproducible.

## Layout

- `src/queue_mm/` — core engine (`lob.py`, `hawkes.py`, `calibrate.py`, `accounting.py`, `policies.py`, `simulator.py`, `experiments.py`)
- `data/` — compact public Deribit `BTC-PERPETUAL` calibration snapshot (`deribit_btc_perp_calibration.json`)
- `tests/` — unit, statistical, Hawkes MLE recovery, queue-diagnostic, and conservation-law tests
- `scripts/` — CLI runners for Deribit calibration, Monte Carlo experiments, and 300 DPI publication figures
- `results/` — serialized experiment summaries (`*.json`) and publication figures (`figures/*.png`)
- `REPORT.md` — quantitative findings and methodology
