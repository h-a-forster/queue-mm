# Quantitative Research Report: FIFO Queue-Priority Market Making under Hawkes Flow, Informed Sweeps, and Latency

## Executive Summary

Textbook Avellaneda–Stoikov (2008) models market making as a continuous-price Brownian mid-price control problem with memoryless Poisson fills. On a real integer-tick FIFO limit order book (LOB), four microstructure realities break that abstraction:

1. **FIFO Price-Time Priority (`q_ahead` / `q_behind`)**: Cancelling and re-quoting resets a resting order to the back of the queue, creating adverse selection bias (small benign trades fill only the front of the queue, whereas large toxic sweeps wipe out the entire level including the back).
2. **Clustered Order Flow (Bivariate Hawkes)**: Self-exciting buy/sell order waves create persistent one-sided runs and heavy-tailed inventory risk even when average trading volume is unchanged.
3. **Informed Toxic Sweeps**: Discrete latent fair-value jumps trigger multi-child sweeps and fast-LP stale-quote cancellations that thin the attacked side *before* the displayed mid-price moves.
4. **Execution Latency ($\delta$ ms)**: When cancel/replace messages spend $\delta$ ms in flight, defensive cancellations race against subsequent child orders of an informed sweep.

Across **11,200 simulated continuous-time sessions** ($n = 400$ common-random-number paths per configuration, verified to `< 3.6e-13` exact P&L conservation across every path and markout horizon):

- **Curing the Naive-LOB Trap (Exp 1)**: Annualized Sharpe rises monotonically from **$-2.30$** (`naive-fixed`) $\to$ **$+1.70$** (`as-textbook`) $\to$ **$+4.09$** (`obi-skew`) $\to$ **$+5.76$** (`hawkes-toxic`) $\to$ **$+5.88$** (`queue-aware-full`), while net 5s edge per lot expands **10.8×** over `as-textbook` ($+0.015 \to +0.161$ ticks/lot) and inventory SD drops by **43%** ($2.23 \to 1.27$ lots).
- **Cancel-vs-Queue-Priority Hump (Exp 2)**: Sweeping re-quote hysteresis $h \in \{0, 0.25, 0.5, 1.0, 2.0\}$ ticks exposes a clean non-monotonic inverted-U peaking at **$h = 0.25$ ticks** (Sharpe **$+6.42$**, PnL **$+\$0.0811 \pm \$0.0197$**), compared to **$+4.42$** at $h = 0$ (641 cancel/replaces per session destroying queue priority) and **$-0.99$** at $h = 2.0$ (toxic sweep share doubling to **27.0%** from stale-quote pick-off).
- **Latency Cliff (Exp 3)**: Raising maker cancel/replace latency from $0$ ms to $250$ ms collapses Sharpe monotonically from **$+8.15$** to **$-6.37$**, crossing break-even sharply between **$5$ ms ($+6.25$)** and **$20$ ms ($-1.29$)** as the 5s volume-weighted markout deepens from **$-0.648$ ticks** to **$-0.960$ ticks** (below the $-0.81$-tick gross spread break-even).
- **Poisson Models Understate Tail Risk (Exp 4)**: Increasing Hawkes branching ratio $\rho$ from $0.0$ (Poisson, Fano $= 0.99$) to $0.8$ (strongly clustered, Fano $= 13.55$) at **constant stationary arrival rate** ($\bar{\lambda} = 1.60$/s/side) degrades `as-textbook` 5% CVaR by **77%** ($-\$0.669 \to -\$1.184$) and turns mean P&L negative ($-\$0.0644$), whereas `queue-aware-full` holds 5% CVaR nearly flat ($-\$0.369 \to -\$0.401$, **3.0× smaller tail loss**), caps P99 max $|I_t|$ at $5.0$ lots (vs $12.0$ lots), and is the **only** policy remaining profitable at $\rho = 0.8$.

---

## 1. Engine Methodology & Verification

### 1.1 Integer-Tick FIFO LOB (`src/queue_mm/lob.py`)
- Exact integer price ticks (`tick_size = $0.01`, initial touch `10000 / 10001`, 6 multi-level depths per side, base top depth 14 lots).
- Each active maker quote tracks exact `(q_ahead, qty, q_behind)` satisfying the invariant `q_ahead + q_behind == bg_depth(price)` on every event.
- Background passive arrivals join `q_behind`; background cancellations draw proportionally across `(q_ahead, q_behind)` (with optional front-of-queue bias during fast stale-quote pulls); aggressive market orders match strictly `q_ahead -> maker -> q_behind` across price levels.
- Cancelling and re-quoting—even at the identical tick—resets `q_ahead = bg_depth(price)` and `q_behind = 0`.

### 1.2 Bivariate Hawkes Flow, Informed Sweeps & Latency (`hawkes.py`, `simulator.py`)
- Aggressive buy/sell flow follows an exponential bivariate Hawkes process simulated via exact Ogata thinning:
  $$\lambda_b(t) = \mu_b + \alpha_s R_b(t) + \alpha_c R_s(t), \qquad \lambda_s(t) = \mu_s + \alpha_c R_b(t) + \alpha_s R_s(t),$$
  with $\rho = (\alpha_s + \alpha_c)/\beta < 1$, $\alpha_s / (\alpha_s + \alpha_c) = 0.88$, $\beta = 1.6\,\text{s}^{-1}$, and exact stationary intensity per side $\bar{\lambda} = \mu / (1 - \rho) = 1.6\,\text{s}^{-1}$.
- Analytical verification in `tests/test_hawkes.py` confirms:
  1. Empirical arrival rate matches $\mu / (1 - \rho)$ across $\rho \in \{0.0, 0.3, 0.6, 0.8\}$.
  2. Positive decaying lag-1 / lag-2 trade-sign autocorrelation and count overdispersion ($\text{Fano} > 1$) for $\rho > 0$ vs $\text{ACF}(1) \approx 0, \text{Fano} \approx 1$ for Poisson.
  3. Exact time-rescaling theorem: compensator increments $\Delta \Lambda_k = \int_{t_{k-1}}^{t_k} (\lambda_b + \lambda_s)\,du$ pass a one-sample Kolmogorov–Smirnov test against $\text{Exp}(1)$.
- Latent fair value $V_t$ evolves via diffusion ($\sigma_V = 0.20$ ticks/$\sqrt{\text{s}}$) plus Poisson information jumps ($\lambda_J = 0.14\,\text{s}^{-1}$, jump magnitude $2.2$–$4.2$ ticks). Each jump prompts fast background LPs to thin stale depth on the attacked side (shifting OBI while leaving the touch mid initially intact) followed 8–16 ms later by a 3–5 child informed sweep (mean 28 ms inter-child spacing).
- **Information boundary**: Quoting policies observe *only* public LOB state (touch prices, depths, OBI, microprice), public trade-tape-derived online Hawkes intensities $(\hat{\lambda}_b, \hat{\lambda}_s)$, and their own inventory/queue state—never $V_t$.

### 1.3 Exact P&L & Markout Attribution (`src/queue_mm/accounting.py`)
For fills $k = 1, \dots, N$ with direction $s_k \in \{+1, -1\}$, quantity $q_k$, fill price $p_k$, pre-trade mid $m_k$, fee $f_k$, terminal mid $m_T$, and markout horizon $\tau \in \{1\text{s}, 5\text{s}, 30\text{s}\}$ with $m_k^{(\tau)} = m(\min(t_k + \tau, T))$:

$$\Pi_{\text{total}} = C_T + I_T m_T = \underbrace{\sum_k s_k q_k (m_k - p_k)}_{\text{Gross Spread Capture}} + \underbrace{\sum_k s_k q_k (m_k^{(\tau)} - m_k)}_{\text{Adverse Selection }(\tau)} + \underbrace{\sum_k s_k q_k (m_T - m_k^{(\tau)})}_{\text{Inventory Drift MTM }(\tau)} + \underbrace{\sum_k (-f_k)}_{\text{Net Fees / Rebates}}.$$

Using Shewchuk full-precision summation (`math.fsum`), this conservation identity is asserted to `< 1e-12` on **100% of simulated paths** (observed maximum error across all 11,200 paths: `3.6e-13`).

---

## 2. Experiment 1: Curing the Naive-LOB Trap

**Setup**: Baseline clustered regime ($\rho = 0.60$, $\bar{\lambda} = 1.6$/s/side, informed sweeps active, maker latency $\delta = 5$ ms, maker rebate $-\$0.0001$/lot, $T = 100$ s, $n = 400$ paired paths).

| Policy | Mean P&L ($\pm 95\%$ CI) | Ann. Sharpe | % Losing | Gross Spread | Adv. Sel. (5s) | Inv. Drift (5s) | Net Fees | Net 5s Edge (ticks/lot) | Inv. SD | Toxic Fill % | Cancel/Rep |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `naive-fixed` | $-\$0.2000 \pm 0.1354$ | $-2.30$ | 44.0% | $+\$1.0597$ | $-\$1.2512$ | $-\$0.0231$ | $+\$0.0146$ | $-0.133$ | 5.61 | 23.9% | 72 |
| `as-textbook` | $+\$0.0350 \pm 0.0320$ | $+1.70$ | 38.2% | $+\$0.9700$ | $-\$0.9486$ | $+\$0.0023$ | $+\$0.0113$ | $+0.015$ | 2.23 | 23.2% | 96 |
| `obi-skew` | $+\$0.0804 \pm 0.0305$ | $+4.09$ | 34.5% | $+\$0.6846$ | $-\$0.6289$ | $+\$0.0157$ | $+\$0.0090$ | $+0.063$ | 1.97 | 18.7% | 538 |
| `hawkes-toxic` | $+\$0.0712 \pm 0.0192$ | $+5.76$ | 36.0% | $+\$0.3869$ | $-\$0.3277$ | $+\$0.0066$ | $+\$0.0054$ | $+0.108$ | 1.33 | 10.7% | 258 |
| **`queue-aware-full`** | **$+\$0.0746 \pm 0.0197$** | **$+5.88$** | **33.8%** | **$+\$0.4365$** | **$-\$0.3503$** | **$-\$0.0168$** | **$+\$0.0052$** | **$+0.161$** | **1.27** | **15.3%** | **147** |

![Experiment 1: Policy Comparison and Exact P&L Decomposition](results/figures/fig1_naive_lob_trap.png)

**Key Takeaways**:
- `naive-fixed` captures the largest raw spread ($+\$1.06$) but surrenders $-\$1.25$ in 5s adverse selection and suffers massive unhedged inventory swings (`InvSD = 5.61`, `P99 |I| = 43` lots, 5% CVaR $= -\$4.37$).
- `as-textbook` tames inventory variance via reservation-price skew (`InvSD = 2.23`), yet because it reads only the displayed mid-price, it still suffers **23.2% toxic fills** and loses 98% of its gross spread to 5s adverse selection (net edge $+0.015$ ticks/lot).
- `obi-skew` reacts to fast-LP thinning before mid moves, cutting toxic fills to 18.7% and raising Sharpe to $+4.09$, but pays a steep queue-churn tax (**538 cancel/replaces per session**).
- `hawkes-toxic` adds online trade-burst detection, cutting toxic fill share to **10.7%** and lifting Sharpe to $+5.76$, though zero hysteresis still forfeits benign spread ($+\$0.387$).
- `queue-aware-full` adds state-dependent sticky-queue hysteresis (preserving priority during benign noise, dropping hysteresis immediately under toxicity pressure) plus a hard inventory cap: it slashes cancel/replaces by **43%** vs `hawkes-toxic` ($258 \to 147$), boosts Gross Spread Capture by **+12.8%** ($+\$0.387 \to +\$0.437$), achieves the highest per-fill net edge (**$+0.161$ ticks/lot**), lowest losing-session rate (**33.8%**), tightest inventory risk (`InvSD = 1.27`), and highest Sharpe (**$+5.88$**).

---

## 3. Experiment 2: The Cancel-vs-Queue-Priority Tradeoff

**Setup**: Sweep re-quote hysteresis $h \in \{0.0, 0.25, 0.5, 1.0, 2.0\}$ ticks on the sticky-queue policy (emergency pull disabled so $h$ cleanly governs quote stickiness; $n = 400$ paired paths).

| Hysteresis $h$ (ticks) | Mean P&L ($\pm 95\%$ CI) | Ann. Sharpe | Gross Spread | Adv. Sel. (5s) | Benign Vol. (lots) | Toxic Fill % | Cancel/Rep | Net 5s Edge (ticks/lot) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `0.00` | $+\$0.0548 \pm 0.0193$ | $+4.42$ | $+\$0.4200$ | $-\$0.3590$ | 49.0 | 13.5% | 641 | $+0.101$ |
| **`0.25`** | **$+\$0.0811 \pm 0.0197$** | **$+6.42$** | **$+\$0.4880$** | **$-\$0.4256$** | **49.9** | **16.2%** | **387** | **$+0.106$** |
| `0.50` | $+\$0.0712 \pm 0.0195$ | $+5.68$ | $+\$0.5082$ | $-\$0.4382$ | 47.8 | 18.7% | 253 | $+0.109$ |
| `1.00` | $+\$0.0556 \pm 0.0192$ | $+4.51$ | $+\$0.4984$ | $-\$0.4438$ | 49.0 | 19.8% | 154 | $+0.087$ |
| `2.00` | $-\$0.0145 \pm 0.0227$ | $-0.99$ | $+\$0.4530$ | $-\$0.4834$ | 40.7 | 27.0% | 41 | $-0.053$ |

![Experiment 2: Cancel-vs-Queue-Priority Hysteresis Tradeoff](results/figures/fig2_cancel_vs_queue_tradeoff.png)

**Mechanism**:
- **Left tail ($h = 0.00$, Queue Churn Trap)**: Micro-fluctuations in OBI trigger **641 cancel/replaces per session**, repeatedly resetting resting orders to `q_ahead = bg_depth`. Although toxic share is lowest (13.5%), gross spread capture drops sharply ($+\$0.420$), pulling Sharpe down to $+4.42$.
- **Interior optimum ($h = 0.25$–$0.50$ ticks)**: Cuts cancel/replace churn by 40–60%, retains front-of-queue priority during benign noise (peak benign fills $49.9$ lots, Gross Spread $+\$0.488$–$\$0.508$), and delivers peak Sharpe **$+6.42$**.
- **Right tail ($h = 2.00$, Stale-Quote Pick-Off)**: Cancels plunge to 41/session, leaving front-of-queue quotes exposed through multi-tick fair-value shifts. Toxic fill share doubles to **27.0%**, 5s adverse selection ($-\$0.483$) overwhelms spread capture ($+\$0.453$), and Sharpe flips negative (**$-0.99$**).

---

## 4. Experiment 3: Latency & Post-Fill Adverse-Selection Markout Curve

**Setup**: Sweep maker cancel/replace propagation latency $\delta \in \{0, 5, 20, 50, 100, 250\}$ ms on `queue-aware-full` ($n = 400$ paired paths).

| Latency $\delta$ (ms) | Mean P&L ($\pm 95\%$ CI) | Ann. Sharpe | Toxic Fill % | MO(0s) | MO(0.1s) | MO(1s) | MO(5s) | MO(30s) | Net 5s Edge (ticks/lot) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `0 ms` | $+\$0.1068 \pm 0.0204$ | $+8.15$ | 13.2% | $-0.226$ | $-0.504$ | $-0.619$ | $-0.648$ | $-0.660$ | $+0.199$ |
| `5 ms` | $+\$0.0840 \pm 0.0209$ | $+6.25$ | 15.5% | $-0.259$ | $-0.567$ | $-0.688$ | $-0.691$ | $-0.706$ | $+0.145$ |
| `20 ms` | $-\$0.0187 \pm 0.0225$ | $-1.29$ | 21.2% | $-0.321$ | $-0.704$ | $-0.815$ | $-0.859$ | $-0.867$ | $-0.040$ |
| `50 ms` | $-\$0.0367 \pm 0.0218$ | $-2.62$ | 24.1% | $-0.356$ | $-0.763$ | $-0.878$ | $-0.885$ | $-0.864$ | $-0.085$ |
| `100 ms` | $-\$0.0702 \pm 0.0234$ | $-4.67$ | 24.7% | $-0.371$ | $-0.764$ | $-0.914$ | $-0.947$ | $-0.933$ | $-0.157$ |
| `250 ms` | $-\$0.0935 \pm 0.0229$ | $-6.37$ | 23.9% | $-0.396$ | $-0.789$ | $-0.947$ | $-0.960$ | $-0.964$ | $-0.190$ |

![Experiment 3: Latency Toxicity and Post-Fill Markout Curves](results/figures/fig3_latency_markout_curve.png)

**Key Takeaways**:
- Over **75% of total 30s adverse selection** materializes inside the first **$0.5$ seconds** post-fill, matching empirical electronic-market markout profiles.
- Because initial informed child orders arrive 8–16 ms after a jump (followed by child waves every ~28 ms), a maker with $\delta \le 5$ ms routinely cancels *between* the OBI/first-print signal and the full level sweep (MO5 $= -0.648$ to $-0.691$ ticks, comfortably above the $-0.81$-tick gross spread break-even).
- Once latency exceeds **$20$ ms**, defensive cancels arrive *after* the toxic sweep has already cleared the level; the markout curve plunges below $-0.81$ ticks, toxic fill share jumps from 13.2% to 24.7%, and the **exact same quoting intelligence** flips from **Sharpe $+8.15$ to $-6.37$**.

---

## 5. Experiment 4: Hawkes Clustering Stress Test

**Setup**: Sweep branching ratio $\rho \in \{0.0, 0.3, 0.6, 0.8\}$ while fixing the analytical stationary arrival rate $\bar{\lambda} = \mu/(1-\rho) = 1.60$/s/side ($\mu(\rho) = 1.60(1-\rho)$), isolating pure order-flow clustering from volume ($n = 400$ paired paths).

### Hawkes Regime Diagnostics (6,000s verification per regime)
| $\rho$ | $\mu$/side | Analytical $\bar{\lambda}$ | Empirical $\hat{\lambda}$ | Lag-1 Sign ACF | Lag-2 Sign ACF | 5s Fano Factor |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `0.0` (Poisson) | 1.60 | 1.60/s | 1.61/s | $+0.000$ | $-0.003$ | 0.99 |
| `0.3` | 1.12 | 1.60/s | 1.60/s | $+0.083$ | $+0.069$ | 1.73 |
| `0.6` | 0.64 | 1.60/s | 1.60/s | $+0.185$ | $+0.153$ | 4.30 |
| `0.8` | 0.32 | 1.60/s | 1.63/s | $+0.256$ | $+0.208$ | 13.55 |

### Tail Risk & Performance Comparison Across Clustering Regimes
| $\rho$ | Policy | Mean P&L | Ann. Sharpe | Inv. SD | P95 max $|I_t|$ | P99 max $|I_t|$ | 5% Session CVaR |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `0.0` | `as-textbook` | $+\$0.1655$ | $+9.33$ | 1.88 | 9.0 | 10.0 | $-\$0.669$ |
| `0.0` | `obi-skew` | $+\$0.1628$ | $+10.35$ | 1.74 | 6.0 | 7.0 | $-\$0.408$ |
| `0.0` | **`queue-aware-full`** | **$+\$0.2244$** | **$+14.63$** | **1.69** | **6.0** | **6.0** | **$-\$0.369$** |
| `0.3` | `as-textbook` | $+\$0.0817$ | $+3.88$ | 2.02 | 10.0 | 11.0 | $-\$0.889$ |
| `0.3` | `obi-skew` | $+\$0.1630$ | $+10.34$ | 1.82 | 7.0 | 7.0 | $-\$0.435$ |
| `0.3` | **`queue-aware-full`** | **$+\$0.1761$** | **$+12.54$** | **1.50** | **5.0** | **6.0** | **$-\$0.323$** |
| `0.6` | `as-textbook` | $+\$0.0782$ | $+3.95$ | 2.12 | 9.0 | 10.0 | $-\$0.805$ |
| `0.6` | `obi-skew` | $+\$0.1023$ | $+5.60$ | 1.95 | 7.0 | 8.0 | $-\$0.693$ |
| `0.6` | **`queue-aware-full`** | **$+\$0.0879$** | **$+7.42$** | **1.29** | **5.0** | **5.0** | **$-\$0.336$** |
| `0.8` | `as-textbook` | $-\$0.0644$ | $-2.49$ | 2.47 | 10.0 | 12.0 | $-\$1.184$ |
| `0.8` | `obi-skew` | $-\$0.0303$ | $-1.41$ | 2.20 | 9.0 | 11.0 | $-\$0.893$ |
| `0.8` | **`queue-aware-full`** | **$+\$0.0117$** | **$+0.98$** | **1.24** | **5.0** | **5.0** | **$-\$0.401$** |

![Experiment 4: Hawkes Clustering Stress Test](results/figures/fig4_hawkes_clustering_stress.png)

**Key Takeaways**:
- Under pure Poisson flow ($\rho = 0.0$), `as-textbook` looks deceptively strong (Sharpe $+9.33$, CVaR $-\$0.67$)—illustrating why Poisson-only LOB backtests routinely overstate real-world market-making stability.
- As clustering intensifies to $\rho = 0.8$ (Fano factor $13.55\times$, lag-1 sign autocorrelation $+0.256$) at **zero change in average trading volume**, sustained one-sided bursts overwhelm Poisson-calibrated skew: `as-textbook` inventory SD climbs **+31%** ($1.88 \to 2.47$), P99 max inventory expands to $12$ lots, 5% CVaR worsens **+77%** ($-\$0.669 \to -\$1.184$), and Sharpe collapses from $+9.33$ to **$-2.49$**.
- Even `obi-skew` without online Hawkes defense sees P99 max inventory jump from $7 \to 11$ lots and CVaR more than double ($-\$0.408 \to -\$0.893$).
- `queue-aware-full` reacts to live Hawkes intensity surges and enforces its hard cap: its inventory SD actually *declines* under stress ($1.69 \to 1.24$), P99 max $|I_t|$ stays capped at $5$ lots, 5% CVaR remains **$3.0\times$ tighter** than `as-textbook` ($-\$0.401$ vs $-\$1.184$), and it is the only policy maintaining positive expected P&L at $\rho = 0.8$.

---

## 6. Reproducibility

All results and figures are deterministically reproducible from `SeedSequence` master seed `20261218`:

```bash
python -m pytest
ruff check src tests scripts
python scripts/run_experiments.py --paths 400 --seed 20261218 --out results
python scripts/generate_figures.py --results-dir results --figures-dir results/figures
```
