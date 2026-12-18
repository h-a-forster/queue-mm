# queue-mm

**FIFO Queue-Priority Market-Making Engine under Bivariate Hawkes Flow, Informed Toxic Sweeps, and Execution Latency**

`queue-mm` is a continuous-time, discrete-event limit-order-book (LOB) market-making research engine designed to study why textbook Avellaneda–Stoikov (2008) breaks down on real Price-Time Priority exchanges and to quantify the **cancel-vs-queue-priority dilemma**, **millisecond latency toxicity**, and **Hawkes clustering tail risk**.

## Key Capabilities

- **Integer-Tick Multi-Level FIFO LOB (`src/queue_mm/lob.py`)**: Tracks exact `q_ahead` and `q_behind` for every resting maker quote (`q_ahead + q_behind == bg_depth(price)`). Cancelling and re-quoting—even at the same price—resets the order to the back of the queue (`q_ahead = bg_depth`, `q_behind = 0`).
- **Exact Bivariate Hawkes Flow (`src/queue_mm/hawkes.py`)**: Self- and cross-exciting buy/sell aggressive order arrivals simulated via exact Ogata thinning, verified analytically against stationary intensity $\mu/(1-\rho)$, empirical trade-sign autocorrelation, Fano overdispersion, and the time-rescaling theorem (`Exp(1)` compensator increments).
- **Informed Toxic Sweeps & In-Flight Latency (`src/queue_mm/simulator.py`)**: Latent fair-value jumps trigger fast-LP stale-quote thinning and multi-child aggressive sweeps while maker cancel/replace messages experience configurable propagation latency $\delta$ (ms).
- **Exact P&L & Markout Attribution (`src/queue_mm/accounting.py`)**: Decomposes every session into **Gross Spread Capture + Adverse Selection (1s/5s/30s markouts) + Inventory Drift MTM + Net Fees/Rebates**, asserting exact algebraic conservation (`< 1e-12`, observed `< 3.6e-13`) on 100% of paths via Shewchuk summation (`math.fsum`).
- **Five Quoting Policies (`src/queue_mm/policies.py`)**: `naive-fixed`, `as-textbook`, `obi-skew`, `hawkes-toxic`, and `queue-aware-full` (observing strictly public LOB/trade-tape data and own fills—never latent fair value).

## Headline Findings (`n = 400` paired paths per config)

| Experiment | Headline Quantitative Finding | Figure |
| :--- | :--- | :--- |
| **1. Curing the Naive-LOB Trap** | Monotonic Sharpe climb: `naive-fixed` ($-2.30$) $\to$ `as-textbook` ($+1.70$) $\to$ `obi-skew` ($+4.09$) $\to$ `hawkes-toxic` ($+5.76$) $\to$ `queue-aware-full` (**$+5.88$**, **10.8×** higher 5s net edge per lot than `as-textbook`, **43%** lower inventory SD). | [fig1_naive_lob_trap.png](results/figures/fig1_naive_lob_trap.png) |
| **2. Cancel-vs-Queue-Priority Tradeoff** | Non-monotonic inverted-U across hysteresis $h \in [0, 2]$ ticks: peaks at **$h = 0.25$** (Sharpe **$+6.42$**) vs **$+4.42$** at $h = 0$ (641 cancel/replaces destroying priority) and **$-0.99$** at $h = 2.0$ (27.0% toxic fill share). | [fig2_cancel_vs_queue_tradeoff.png](results/figures/fig2_cancel_vs_queue_tradeoff.png) |
| **3. Latency & Markout Curve** | Raising maker latency $\delta$ from $0 \to 250$ ms collapses Sharpe monotonically from **$+8.15 \to -6.37$**, crossing break-even between $5$ ms ($+6.25$) and $20$ ms ($-1.29$) as 5s markout deepens from $-0.65$ to $-0.96$ ticks. | [fig3_latency_markout_curve.png](results/figures/fig3_latency_markout_curve.png) |
| **4. Hawkes Clustering Stress Test** | Sweeping $\rho \in \{0.0, 0.3, 0.6, 0.8\}$ at constant stationary rate ($\bar{\lambda} = 1.6$/s/side) worsens `as-textbook` 5% CVaR by **+77%** ($-\$0.67 \to -\$1.18$), while `queue-aware-full` holds CVaR **3.0× tighter** ($-\$0.40$) and stays profitable at $\rho = 0.8$. | [fig4_hawkes_clustering_stress.png](results/figures/fig4_hawkes_clustering_stress.png) |

See [REPORT.md](REPORT.md) for full methodology, mathematical derivations, tables, and embedded 300 DPI figures.

## Quick Start

```bash
# Install in editable mode with dev tools
uv venv --python 3.12 .venv
uv pip install --python .venv/Scripts/python.exe -e ".[dev]"

# Run full unit, Hawkes analytical, and exact conservation test suite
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
│   ├── policies.py     # 5 quoting policies (strictly public LOB + trade-tape observations)
│   ├── simulator.py    # Continuous-time discrete-event engine with sweeps & latency queue
│   └── experiments.py  # SeedSequence-deterministic parallel Monte Carlo experiment suite
├── tests/              # Unit, FIFO invariant, Hawkes analytical, and conservation tests
├── scripts/            # CLI runners for experiments and 300 DPI publication figures
├── results/            # Serialized experiment JSONs and 300 DPI PNG figures
├── REPORT.md           # Full quantitative research report
└── AGENTS.md           # Project invariants and verification commands
```
