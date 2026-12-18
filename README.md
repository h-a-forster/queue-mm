# queue-mm

**FIFO Queue-Priority Market-Making Engine under Bivariate Hawkes Flow, Informed Toxic Sweeps, and Execution Latency**

`queue-mm` is a continuous-time, discrete-event limit-order-book (LOB) market-making research engine designed to study why textbook Avellaneda–Stoikov (2008) breaks down on real Price-Time Priority exchanges and to quantify the **cancel-vs-queue-priority dilemma**, **millisecond latency toxicity**, and **Hawkes clustering tail risk**.

## Key Capabilities

- **Integer-Tick Multi-Level FIFO LOB (`src/queue_mm/lob.py`)**: Maintains a 1-tick spread bracketing fair value (widening transiently to 2 ticks only when fair sits within 0.10 ticks of an integer) and tracks exact `q_ahead` and `q_behind` for every resting maker quote (`q_ahead + q_behind == bg_depth(price)`). Background cancellations draw without replacement (exact Hypergeometric when `front_bias == 0`). Cancelling and re-quoting—even at the same price—resets the order to the back of the queue (`q_ahead = bg_depth`, `q_behind = 0`).
- **Exact Bivariate Hawkes Flow (`src/queue_mm/hawkes.py`)**: Self- and cross-exciting buy/sell aggressive order arrivals simulated via exact Ogata thinning, verified analytically against stationary intensity $\mu/(1-\rho)$, empirical trade-sign autocorrelation, Fano overdispersion, and both aggregate and per-side bivariate time-rescaling (`Exp(1)` compensator increments).
- **Strictly Causal Informed Sweeps, Latency & Exact CRN (`src/queue_mm/simulator.py`)**: Latent fair-value jumps trigger fast-LP stale-quote thinning and multi-child aggressive sweeps while maker cancel/replace messages experience configurable propagation latency $\delta$ (ms). All aggressive trade prints update `OnlineHawkesTracker` with uniform public `weight=1.0`, makers wake strictly on public LOB/tape events, and dedicated RNG sub-streams guarantee exact Common Random Numbers (CRN) across compared policies and latencies.
- **Exact P&L & Markout Attribution (`src/queue_mm/accounting.py`)**: Decomposes every session into **Gross Spread Capture + Adverse Selection (1s/5s/30s markouts) + Inventory Drift MTM + Net Fees/Rebates**, asserting exact algebraic conservation (`< 1e-12`, observed `< 4.2e-13`) on 100% of paths via Shewchuk summation (`math.fsum`), and reports both cancel/replaces and pure quote-pull cancellations.
- **Five Nested Quoting Policies (`src/queue_mm/policies.py`)**: `naive-fixed`, `as-textbook`, `obi-skew`, `hawkes-toxic`, and `queue-aware-full` (observing strictly public LOB/trade-tape data and own fills—never latent fair value).

## Headline Findings (`n = 400` exact-CRN paired paths per config)

| Experiment | Headline Quantitative Finding | Figure |
| :--- | :--- | :--- |
| **1. Curing the Naive-LOB Trap** | Mid-only policies lose money on a 1-tick FIFO book (`naive-fixed` Sh $-1.70$, `as-textbook` Sh $-4.89$), while microstructure-aware policies jump above Sh $+10.6$; `queue-aware-full` delivers the highest 5s net edge (**$+0.138$ ticks/lot**), lowest loss rate (**22.5%**), and **22% fewer total cancels** than `obi-skew` ($284$ vs $363$). | [fig1_naive_lob_trap.png](results/figures/fig1_naive_lob_trap.png) |
| **2. Cancel-vs-Queue-Priority Tradeoff** | Non-monotonic inverted-U across hysteresis $h \in [0, 2]$ ticks: peaks at **$h = 0.15$** (P&L **$+\$0.0696$**, Sh **$+9.50$**, $+15.3\%$ benign volume, $-40\%$ cancels) vs **$+9.14$** at $h = 0$ (411 cancels) and **$-1.26$** at $h = 2.0$ (34.3% toxic fill share). | [fig2_cancel_vs_queue_tradeoff.png](results/figures/fig2_cancel_vs_queue_tradeoff.png) |
| **3. Latency & Markout Curve** | Raising maker latency $\delta$ from $0 \to 250$ ms collapses Sharpe monotonically from **$+10.79 \to -8.83$**, crossing break-even between $5$ ms ($+8.98$) and $20$ ms ($-1.88$) as 5s markout deepens from $-0.399$ to $-0.772$ ticks (across the $-0.58$-tick break-even). | [fig3_latency_markout_curve.png](results/figures/fig3_latency_markout_curve.png) |
| **4. Hawkes Clustering Stress Test** | Sweeping $\rho \in \{0.0, 0.3, 0.6, 0.8\}$ at constant stationary rate ($\bar{\lambda} = 1.60$/s/side) worsens `as-textbook` 5% CVaR by **+84%** ($-\$0.187 \to -\$0.344$, flipping Sh $+5.47 \to -8.22$), while `queue-aware-full` leads mean P&L across all four regimes and holds $\rho = 0.8$ Sharpe at **$+6.15$** ($31\%$ tighter CVaR than `as-textbook`). | [fig4_hawkes_clustering_stress.png](results/figures/fig4_hawkes_clustering_stress.png) |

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

# Reproduce all 4 Monte Carlo experiments (400 paths/config) and 300 DPI figures
.venv/Scripts/python.exe scripts/run_experiments.py --paths 400 --seed 20261218 --out results
.venv/Scripts/python.exe scripts/generate_figures.py --results-dir results --figures-dir results/figures
```

## Repository Structure

```text
queue-mm/
├── src/queue_mm/
│   ├── lob.py          # Integer-tick multi-level FIFO LOB with q_ahead/q_behind tracking
│   ├── hawkes.py       # Exact bivariate Ogata thinning Hawkes simulator & online tracker
│   ├── accounting.py   # Exact 4-term P&L & post-fill markout attribution (< 1e-12)
│   ├── policies.py     # 5 nested quoting policies (strictly public LOB + trade-tape state)
│   ├── simulator.py    # Continuous-time discrete-event engine with sweeps, latency & CRN
│   └── experiments.py  # SeedSequence-deterministic parallel Monte Carlo experiment suite
├── tests/              # Unit, causality, FIFO invariant, Hawkes, and conservation tests
├── scripts/            # CLI runners for experiments and 300 DPI publication figures
├── results/            # Serialized experiment JSONs and 300 DPI PNG figures
├── REPORT.md           # Full quantitative research report
└── AGENTS.md           # Project invariants and verification commands
```
