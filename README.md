# queue-mm

**FIFO Queue-Priority Market-Making Engine under Bivariate Hawkes Flow, Informed Toxic Sweeps, and Execution Latency**

`queue-mm` is a continuous-time, discrete-event limit-order-book (LOB) market-making research engine designed to study why textbook Avellaneda–Stoikov (2008) breaks down on real Price-Time Priority exchanges and to quantify the **cancel-vs-queue-priority dilemma**, **millisecond latency toxicity**, and **Hawkes clustering tail risk**.

## Key Capabilities

- **Integer-Tick Multi-Level FIFO LOB (`src/queue_mm/lob.py`)**: Maintains a 1-tick spread bracketing fair value (widening transiently to 2 ticks only when fair sits within 0.10 ticks of an integer) and tracks exact `q_ahead` and `q_behind` for every resting maker quote (`q_ahead + q_behind == bg_depth(price)`). Background cancellations draw without replacement (exact Hypergeometric when `front_bias == 0`). Cancelling and re-quoting—even at the same price—resets the order to the back of the queue (`q_ahead = bg_depth`, `q_behind = 0`).
- **Exact Bivariate Hawkes Flow & Real Exchange MLE Calibration (`src/queue_mm/hawkes.py`, `src/queue_mm/calibrate.py`)**: Self- and cross-exciting buy/sell aggressive order arrivals simulated via exact Ogata thinning, verified analytically against stationary intensity $\mu/(1-\rho)$, empirical trade-sign autocorrelation, Fano overdispersion, and both aggregate and per-side bivariate time-rescaling (`Exp(1)` compensator increments). Includes exact $O(N)$ recursive log-likelihood & analytical-gradient BFGS MLE calibration against live public Deribit `BTC-PERPETUAL` nanosecond trade tapes and L2 top-5 books.
- **Strictly Causal Informed Sweeps, Latency & Exact CRN (`src/queue_mm/simulator.py`)**: Latent fair-value jumps trigger fast-LP stale-quote thinning and multi-child aggressive sweeps while maker cancel/replace messages experience configurable propagation latency $\delta$ (ms). All aggressive trade prints update `OnlineHawkesTracker` with uniform public `weight=1.0`, makers wake strictly on public LOB/tape events, and dedicated RNG sub-streams guarantee exact Common Random Numbers (CRN) across compared policies and latencies.
- **Exact P&L, Markout & Queue-State Attribution (`src/queue_mm/accounting.py`)**: Decomposes every session into **Gross Spread Capture + Adverse Selection (1s/5s/30s markouts) + Inventory Drift MTM + Net Fees/Rebates**, asserting exact algebraic conservation (`< 1e-12`, observed `< 4.6e-13`) on 100% of paths via Shewchuk summation (`math.fsum`), and records optional per-fill queue-position (`q_ahead_at_place`, `q_ahead_before_trade`), resting quote age, and public burst/OBI regime diagnostics.
- **Five Nested Quoting Policies (`src/queue_mm/policies.py`)**: `naive-fixed`, `as-textbook`, `obi-skew`, `hawkes-toxic`, and `queue-aware-full` (observing strictly public LOB/trade-tape data and own fills—never latent fair value).

## Headline Findings (`n = 400` exact-CRN paired paths per config)

| Experiment | Headline Quantitative Finding | Figure |
| :--- | :--- | :--- |
| **1. Curing the Naive-LOB Trap** | Mid-only policies lose money on a 1-tick FIFO book (`naive-fixed` Sh $-1.70$, `as-textbook` Sh $-4.89$), while microstructure-aware policies jump above Sh $+10.6$; `queue-aware-full` delivers the highest 5s net edge (**$+0.138$ ticks/lot**), lowest loss rate (**22.5%**), and **22% fewer total cancels** than `obi-skew` ($284$ vs $363$). | [fig1_naive_lob_trap.png](results/figures/fig1_naive_lob_trap.png) |
| **2. Cancel-vs-Queue-Priority Tradeoff** | Non-monotonic inverted-U across hysteresis $h \in [0, 2]$ ticks: peaks at **$h = 0.15$** (P&L **$+\$0.0696$**, Sh **$+9.50$**, $+15.3\%$ benign volume, $-40\%$ cancels) vs **$+9.14$** at $h = 0$ (411 cancels) and **$-1.26$** at $h = 2.0$ (34.3% toxic fill share). | [fig2_cancel_vs_queue_tradeoff.png](results/figures/fig2_cancel_vs_queue_tradeoff.png) |
| **3. Latency & Markout Curve** | Raising maker latency $\delta$ from $0 \to 250$ ms collapses Sharpe monotonically from **$+10.79 \to -8.83$**, crossing break-even between $5$ ms ($+8.98$) and $20$ ms ($-1.88$) as 5s markout deepens from $-0.399$ to $-0.772$ ticks (across the $-0.58$-tick break-even). | [fig3_latency_markout_curve.png](results/figures/fig3_latency_markout_curve.png) |
| **4. Hawkes Clustering Stress Test** | Sweeping $\rho \in \{0.0, 0.3, 0.6, 0.8\}$ at constant stationary rate ($\bar{\lambda} = 1.60$/s/side) worsens `as-textbook` 5% CVaR by **+84%** ($-\$0.187 \to -\$0.344$, flipping Sh $+5.47 \to -8.22$), while `queue-aware-full` leads mean P&L across all four regimes and holds $\rho = 0.8$ Sharpe at **$+6.15$** ($31\%$ tighter CVaR than `as-textbook`). | [fig4_hawkes_clustering_stress.png](results/figures/fig4_hawkes_clustering_stress.png) |
| **5. Real `BTC-PERPETUAL` Hawkes Calibration** | Exact $O(N)$ bivariate Hawkes MLE on 5-min public Deribit `BTC-PERPETUAL` waves ($\rho = 0.303$, $\beta = 10.48$, $\Delta\text{LL} = +106.6$, per-side $\text{Exp}(1)$ KS $p = 0.084/0.083$, ACF(1) $+0.118$ vs $+0.111$); real clustering cuts active-policy Sharpe **$-11\%$ to $-24\%$** vs Poisson, with `queue-aware-full` delivering the highest 5s net edge (**$+0.307$t/lot**), lowest loss rate (**3.0%**), and tightest 5% CVaR (**$-\$0.034$**). | [fig5_real_btc_hawkes.png](results/figures/fig5_real_btc_hawkes.png) |
| **6. Queue-Position & Age Toxicity Paradox** | Across **110,043 fills**, front-of-queue earns $+0.10$–$0.14$t/lot over back-of-queue in calm flow, but **flips to $-0.530$t (`naive-fixed`) / $-0.473$t (`as-textbook`)** under OBI/Hawkes stress; `queue-aware-full` halves Stressed Front-of-Queue share ($37.2\% \to 17.3\%$) and reverses the Shallow-Book Falling-Knife Trap ($-0.285\text{t} \to +0.166\text{t}$). | [fig6_queue_toxicity_paradox.png](results/figures/fig6_queue_toxicity_paradox.png) |

*Note: Annualized Sharpe scales 100s session Sharpe by $\sqrt{252}$ (treating each session as one trading period).*

See [REPORT.md](REPORT.md) for full methodology, mathematical derivations, tables, and embedded 300 DPI figures.

## Quick Start

```bash
# Install in editable mode with dev tools
uv venv --python 3.12 .venv
uv pip install --python .venv/Scripts/python.exe -e ".[dev]"

# Run full unit, causality, Hawkes analytical, and exact conservation test suite
.venv/Scripts/python.exe -m pytest
.venv/Scripts/ruff.exe check src tests scripts

# Optional: capture fresh 5-min public Deribit BTC-PERPETUAL tape + L2 book and fit Hawkes MLE
.venv/Scripts/python.exe scripts/calibrate_deribit_perp.py --window-s 300 --coalesce-ms 5.0 --out data/deribit_btc_perp_calibration.json

# Reproduce all 6 Monte Carlo experiments (400 paths/config) and 300 DPI figures
.venv/Scripts/python.exe scripts/run_experiments.py --experiments all --paths 400 --seed 20261218 --out results
.venv/Scripts/python.exe scripts/generate_figures.py --results-dir results --figures-dir results/figures
```

## Repository Structure

```text
queue-mm/
├── src/queue_mm/
│   ├── lob.py          # Integer-tick multi-level FIFO LOB with q_ahead/q_behind tracking
│   ├── hawkes.py       # Exact bivariate Ogata thinning Hawkes simulator & online tracker
│   ├── calibrate.py    # Exact O(N) bivariate Hawkes MLE, KS time-rescaling, & Deribit REST capture
│   ├── accounting.py   # Exact 4-term P&L, markout & per-fill queue-toxicity attribution (< 1e-12)
│   ├── policies.py     # 5 nested quoting policies (strictly public LOB + trade-tape state)
│   ├── simulator.py    # Continuous-time discrete-event engine with sweeps, latency & CRN
│   └── experiments.py  # SeedSequence-deterministic parallel Monte Carlo suite (Exp 1-6)
├── data/               # Calibrated public Deribit BTC-PERPETUAL Hawkes snapshot JSON
├── tests/              # Unit, causality, FIFO invariant, Hawkes MLE, and conservation tests
├── scripts/            # CLI runners for calibration, experiments, and 300 DPI figures
├── results/            # Serialized experiment JSONs and 300 DPI PNG figures
├── REPORT.md           # Full quantitative research report
└── AGENTS.md           # Project invariants and verification commands
```
