# queue-mm

**In plain English:** On a modern stock or crypto exchange, resting buy and sell orders wait in a strict first-come, first-served line ("the queue"). A market maker earns the bid-ask spread by standing near the front of that line — but textbook market-making formulas ignore two brutal realities of real exchanges: (1) cancelling an order to tweak your price sends you straight to the **back of the line**, and (2) real trades arrive in contagious bursts rather than smoothly, often led by faster traders picking off stale quotes before you can react.

`queue-mm` is a tick-by-tick order-book simulator calibrated to live Deribit Bitcoin perpetual trades. Six reproducible experiments show:
- **Textbook models break on a 1-tick book:** Classic mid-price formulas lose money once FIFO queue priority and toxic bursts are modeled honestly.
- **Cancel-vs-queue sweet spot:** A small patience threshold (`0.15` ticks) beats both constant re-quoting (losing queue priority) and waiting too long (getting run over).
- **Millisecond latency cliff:** Going from `5 ms` to `20 ms` execution delay flips a profitable strategy to break-even/negative.
- **Real trade bursts matter:** Real Bitcoin trade bursts cause far heavier inventory swings than smooth Poisson models predict.
- **Queue-position paradox:** Standing first in line earns extra edge in calm markets, **but turns sharply negative during bursts** unless you pull quotes when order flow goes one-sided.

<details>
<summary>Key terms (plain English)</summary>

- **Limit Order Book (LOB):** The live list of resting buy and sell orders on an exchange, ranked by price and arrival time.
- **FIFO queue priority:** First-in, first-out ordering at each price level. Cancelling and re-posting an order sends you to the back of the line.
- **Tick:** The smallest allowed price step on an exchange (e.g., $0.50 on Deribit BTC perpetuals).
- **Adverse selection (toxic flow):** Getting filled by a counterparty who knows more than you — right before the price moves against you.
- **Markout:** The price move right after you get filled (e.g., 5 seconds later), measuring whether a fill was profitable or toxic.
- **Hawkes process (order-flow clustering):** A statistical model where each trade temporarily raises the chance of more trades right afterward, capturing real exchange bursts (unlike smooth Poisson arrivals).
- **Order-book imbalance (OBI):** Whether there is much more resting volume on the buy side or the sell side, signalling short-term price pressure.

</details>

---

## Technical Overview

`queue-mm` is a continuous-time, discrete-event limit-order-book (LOB) market-making research engine designed to study why textbook Avellaneda–Stoikov (2008) breaks down on real Price-Time Priority exchanges and to quantify the **cancel-vs-queue-priority dilemma**, **millisecond latency toxicity**, and **Hawkes clustering tail risk**.

## Key Capabilities

- **Integer-Tick Multi-Level FIFO LOB (`src/queue_mm/lob.py`)**: Maintains a 1-tick spread bracketing fair value (widening transiently to 2 ticks only when fair sits within 0.10 ticks of an integer) and tracks exact `q_ahead` and `q_behind` for every resting maker quote (`q_ahead + q_behind == bg_depth(price)`). Background cancellations draw without replacement (exact Hypergeometric when `front_bias == 0`). Cancelling and re-quoting—even at the same price or via post-only display-price sliding—resets the order to the back of the queue (`q_ahead = bg_depth`, `q_behind = 0`), while `post_only=False` enforces FIFO crossing with Self-Trade Prevention (Cancel-Resting).
- **Exact Bivariate Hawkes Flow & Real Exchange MLE Calibration (`src/queue_mm/hawkes.py`, `src/queue_mm/calibrate.py`)**: Self- and cross-exciting buy/sell aggressive order arrivals (including exact Type-I per-side refractory dead-time processes) simulated via exact Ogata thinning, verified analytically against stationary intensity $\mu/(1-\rho)$, empirical trade-sign autocorrelation, Fano overdispersion, and both aggregate and per-side bivariate time-rescaling (`Exp(1)` compensator increments). Includes exact $O(N)$ strictly predictable recursive log-likelihood & analytical-gradient box-projected BFGS MLE (with exact Type-I per-side refractory dead-time censoring adjustment for coalesced order waves) calibrated against live public Deribit `BTC-PERPETUAL` nanosecond trade tapes and L2 top-5 books.
- **Strictly Causal Informed Sweeps, Latency OMS & CRN (`src/queue_mm/simulator.py`)**: Latent fair-value jumps trigger fast-LP stale-quote thinning and multi-child aggressive sweeps while maker cancel/replace messages experience configurable one-way order-entry latency $\delta$ (ms) with `order_id`-bound OMS semantics (preventing stale-replace resurrection of filled orders and anchoring hysteresis on the committed in-flight target). All aggressive trade prints update `OnlineHawkesTracker` with uniform public `weight=1.0`, makers wake strictly on public LOB/tape events, and 6 isolated RNG sub-streams (`rng_exog`, `rng_jumps`, `rng_lp`, `rng_diff`, `rng_book`, `rng_cancel_split`) guarantee exact Common Random Numbers (CRN) across compared policies and latencies (and exact cross-regime CRN for jumps and LP book events in Exp 4–5).
- **Exact P&L, Markout & Queue-State Attribution (`src/queue_mm/accounting.py`)**: Decomposes every session into **Gross Spread Capture + Adverse Selection (1s/5s/30s markouts) + Inventory Drift MTM + Net Fees/Rebates**, asserting exact algebraic conservation (`< 1e-12` at baseline notional, observed `< 4.6e-13`, with ULP scaling for high-notional non-dyadic asset prices) on 100% of paths via Shewchuk summation (`math.fsum`), and records optional per-fill queue-position (`q_ahead_at_place`, `q_ahead_before_trade`), resting quote age, and public burst/OBI regime diagnostics with path-clustered delta-method ratio 95% CIs.
- **Five Nested Quoting Policies (`src/queue_mm/policies.py`)**: `naive-fixed`, `as-textbook`, `obi-skew`, `hawkes-toxic`, and `queue-aware-full` (observing strictly public LOB/trade-tape data and own fills—never latent fair value).

## Headline Findings (`n = 400` exact-CRN paired paths per config)

| Experiment | Headline Quantitative Finding | Figure |
| :--- | :--- | :--- |
| **1. Curing the Naive-LOB Trap** | Mid-only policies lose money on a 1-tick FIFO book (`naive-fixed` Sh $-1.66$, `as-textbook` Sh $-4.69$), while microstructure-aware policies jump to Sh $+9.98$–$+11.11$ (`obi-skew` $+11.07$, `hawkes-toxic` $+11.11$ with lowest $15.9\%$ toxic share); `queue-aware-full` cuts total cancels **22% vs `obi-skew`** ($282$ vs $362$) and **28% vs `hawkes-toxic`** ($391$) while holding P99 $|I| = 4.0$ lots. | [fig1_naive_lob_trap.png](results/figures/fig1_naive_lob_trap.png) |
| **2. Cancel-vs-Queue-Priority Tradeoff** | Non-monotonic inverted-U in session P&L across hysteresis $h \in [0, 2]$ ticks: peaks at **$h = 0.15$** (P&L **$+\$0.0774$**, Sh $+10.20$, $+16.2\%$ benign volume, $-41\%$ cancels) vs $+\$0.0701$ at $h = 0$ (407 cancels) and $-\$0.0270$ (Sh $-1.88$, 34.0% toxic fill share) at $h = 2.0$. | [fig2_cancel_vs_queue_tradeoff.png](results/figures/fig2_cancel_vs_queue_tradeoff.png) |
| **3. Latency & Markout Curve** | Raising maker latency $\delta$ from $0 \to 250$ ms collapses Sharpe monotonically from **$+12.70 \to -7.55$**, hitting break-even at $20$ ms ($+0.31$) from $5$ ms ($+10.74$) as 5s markout deepens from $-0.406$ to $-0.755$ ticks (across the $-0.58$-tick mean gross spread break-even). | [fig3_latency_markout_curve.png](results/figures/fig3_latency_markout_curve.png) |
| **4. Hawkes Clustering Stress Test** | Sweeping $\rho \in \{0.0, 0.3, 0.6, 0.8\}$ at constant stationary rate ($\bar{\lambda} = 1.60$/s/side) worsens `as-textbook` 5% CVaR by **+78%** ($-\$0.205 \to -\$0.365$, flipping Sh $+4.61 \to -8.99$), while `queue-aware-full` leads at $\rho = 0.8$ (P&L $+\$0.0532$, Sh **$+6.39$**, P99 $|I| = 5.0$ vs $8.0$ on `obi-skew`) with **27% tighter CVaR** ($-\$0.265$) than `as-textbook` and **20% tighter** than `obi-skew` ($-\$0.329$). | [fig4_hawkes_clustering_stress.png](results/figures/fig4_hawkes_clustering_stress.png) |
| **5. Real `BTC-PERPETUAL` Hawkes Calibration** | Exact dead-time-adjusted $O(N)$ bivariate Hawkes MLE on 5-min public Deribit `BTC-PERPETUAL` 10 ms waves ($\rho = 0.347$, $\beta = 7.84$, $\Delta\text{LL} = +82.0$, exact $\text{Exp}(1)$ KS passes total $p = 0.050$, buy $p = 0.149$, sell $p = 0.066$, Type-I MC 1s Fano $1.75$ vs $1.88$ emp.); keeping the deployed Hawkes detector active in both regimes, real clustering cuts active-policy Sharpe **$-11.0\%$ to $-17.5\%$**, while `queue-aware-full` leads 5s net edge (**$+0.287$t/lot**), holds P99 $|I| = 5.0$, and cuts cancels **20%** vs `obi-skew`. | [fig5_real_btc_hawkes.png](results/figures/fig5_real_btc_hawkes.png) |
| **6. Queue-Position & Age Toxicity Paradox** | Across **109,239 fills** (path-clustered CIs), front-of-queue earns $+0.05$–$0.12$t/lot over back-of-queue in calm flow on every policy, but **flips to $-0.525$t (`naive-fixed`) / $-0.444$t (`as-textbook`)** under OBI/Hawkes stress; `queue-aware-full` cuts Stressed Front-of-Queue share by **54%** ($37.0\% \to 17.0\%$) and reverses the Shallow-Book Falling-Knife Trap ($-0.287\text{t} \to +0.270\text{t}$). | [fig6_queue_toxicity_paradox.png](results/figures/fig6_queue_toxicity_paradox.png) |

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
.venv/Scripts/python.exe scripts/calibrate_deribit_perp.py --window-s 300 --coalesce-ms 10.0 --out data/deribit_btc_perp_calibration.json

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
