# queue-mm

FIFO queue-priority limit-order-book market-making research engine.

## Verification

```powershell
.venv\Scripts\python.exe -m pytest
.venv\Scripts\ruff.exe check src tests scripts
```

## Key Invariants

- **Integer-tick FIFO book (`src/queue_mm/lob.py`)**: All price levels are exact integer ticks. Resting maker orders explicitly track `q_ahead` and `q_behind`. Cancelling and re-quoting (even at the same price) resets the order to the back of the queue (`q_ahead = bg_qty(price)`, `q_behind = 0`).
- **Exact P&L conservation (`src/queue_mm/accounting.py`)**: For every simulated path and every markout horizon (`1s`, `5s`, `30s`), `gross_spread + adverse_selection(tau) + inventory_drift_mtm(tau) + net_fees == exact_total_pnl` within `1e-12`.
- **Hawkes verification (`src/queue_mm/hawkes.py`)**: Bivariate Ogata thinning simulator is verified against analytical stationary intensity `mu / (1 - rho)`, positive empirical trade-sign autocorrelation for `alpha_self > alpha_cross`, overdispersion (`Fano > 1`), and the time-rescaling theorem (`Exp(1)` compensator increments).
- **Information boundary (`src/queue_mm/policies.py`)**: Quoting policies consume only public LOB state, public trade-tape-derived online Hawkes intensities, and their own fills/inventory — never the latent fair value `V_t`.
- **Determinism (`scripts/run_experiments.py`)**: Every Monte Carlo experiment uses explicit `SeedSequence`-derived per-path seeds so results are bit-for-bit reproducible.

## Layout

- `src/queue_mm/` — core engine (`lob.py`, `hawkes.py`, `accounting.py`, `policies.py`, `simulator.py`, `experiments.py`)
- `tests/` — unit, statistical, and conservation-law tests
- `scripts/` — CLI runners for experiments and 300 DPI publication figures
- `results/` — serialized experiment summaries (`*.json`) and publication figures (`figures/*.png`)
- `REPORT.md` — quantitative findings and methodology
