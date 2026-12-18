# Quantitative Research Report: FIFO Queue-Priority Market Making under Hawkes Flow, Informed Sweeps, and Latency

## Executive Summary

Textbook Avellaneda–Stoikov (2008) models market making as a continuous-price Brownian mid-price control problem with memoryless Poisson fills. On a real 1-tick-wide integer-tick FIFO limit order book (LOB), four microstructure realities break that abstraction:

1. **FIFO Price-Time Priority (`q_ahead` / `q_behind`)**: When the spread is 1 tick wide, makers cannot step inside the spread at `q_ahead = 0`—they must earn priority at the touch. Cancelling and re-quoting resets a resting order to the back of the queue, creating adverse selection bias (small benign trades fill only the front of the queue, whereas large toxic sweeps wipe out the entire level including the back).
2. **Clustered Order Flow (Bivariate Hawkes)**: Self-exciting buy/sell order waves create persistent one-sided runs and heavy-tailed inventory risk even when average trading volume is unchanged.
3. **Informed Toxic Sweeps**: Discrete latent fair-value jumps trigger multi-child sweeps and fast-LP stale-quote cancellations that thin the attacked side *before* the displayed mid-price moves.
4. **Execution Latency ($\delta$ ms)**: When cancel/replace messages spend $\delta$ ms in flight, defensive cancellations race against subsequent child orders of an informed sweep.

Across **11,600 simulated continuous-time sessions** ($n = 400$ exact Common-Random-Number paired paths per configuration, verified to `< 4.2e-13` exact P&L conservation across every path and markout horizon; annualized Sharpe scales 100s session Sharpe by $\sqrt{252}$):

- **Curing the Naive-LOB Trap (Exp 1)**: Mid-only policies lose money on a 1-tick FIFO book—`naive-fixed` (Sharpe **$-1.70$**, 5% CVaR $-\$3.219$) and `as-textbook` (Sharpe **$-4.89$**, net 5s edge $-0.059$ ticks/lot). Adding public OBI/microprice jumps Sharpe to **$+11.44$** (`obi-skew`), though with **363 cancellations/session**. `hawkes-toxic` cuts toxic fill share to the lowest level (**16.1%**) and tightest 5% CVaR ($-\$0.153$). `queue-aware-full` adds state-dependent sticky-queue hysteresis and an inventory cap: it matches `obi-skew` within 1 SE on session P&L ($+\$0.0778 \pm 0.0109$ vs $+\$0.0807 \pm 0.0110$, Sharpe **$+11.06$**) while achieving the **highest per-lot 5s net edge** (**$+0.138$ ticks/lot**, $+23\%$ over `obi-skew`), **lowest losing-session rate** (**22.5%**), tighter P99 inventory ($4.0$ vs $6.0$ lots), and **22% fewer total cancellations** ($284$ vs $363$).
- **Cancel-vs-Queue-Priority Hump (Exp 2)**: Sweeping re-quote hysteresis $h \in \{0.00, 0.15, 0.25, 0.50, 1.00, 2.00\}$ ticks exposes a clean non-monotonic inverted-U peaking at **$h = 0.15$ ticks** (~30% of the 0.50-tick half-spread: Sharpe **$+9.50$**, P&L **$+\$0.0696 \pm \$0.0114$**, benign volume $+15.3\%$ to $40.8$ lots, cancels $-40\%$ to $245$), compared to **$+9.14$** at $h = 0$ (411 cancel/replaces destroying queue priority) and **$-1.26$** at $h = 2.0$ (toxic sweep share more than doubling to **34.3%** from stale-quote pick-off).
- **Latency Cliff (Exp 3)**: Raising maker cancel/replace latency from $0$ ms to $250$ ms collapses Sharpe monotonically from **$+10.79$** to **$-8.83$**, crossing break-even sharply between **$5$ ms ($+8.98$)** and **$20$ ms ($-1.88$)** as the 5s volume-weighted markout deepens from **$-0.399$ ticks** ($0$ ms) and **$-0.447$ ticks** ($5$ ms) to **$-0.615$ ticks** ($20$ ms) and **$-0.772$ ticks** ($250$ ms), crossing the $-0.58$-tick gross spread break-even.
- **Poisson Models Understate Tail Risk (Exp 4)**: Increasing Hawkes branching ratio $\rho$ from $0.0$ (Poisson, Fano $= 0.99$) to $0.8$ (strongly clustered, Fano $= 13.55$) at **constant stationary arrival rate** ($\bar{\lambda} = 1.60$/s/side) flips `as-textbook` from profitable ($+\$0.0326$, Sharpe **$+5.47$**) to deeply negative ($-\$0.0663$, Sharpe **$-8.22$**) and worsens its 5% CVaR by **+84%** ($-\$0.187 \to -\$0.344$). `obi-skew` sees its 5% CVaR worsen **+91%** ($-\$0.129 \to -\$0.247$) and P99 max $|I_t|$ rise to $7.0$ lots. `queue-aware-full` achieves the **highest mean P&L in every regime** ($\rho = 0.0, 0.3, 0.6, 0.8$), highest Sharpe under clustering ($+9.80$ at $\rho = 0.6$, **$+6.15$** at $\rho = 0.8$), and tightest 5% CVaR under stress ($-\$0.184$ at $\rho = 0.6$, **$-\$0.237$** at $\rho = 0.8$, **31% tighter** than `as-textbook`).

---

## 1. Engine Methodology & Verification

### 1.1 Integer-Tick FIFO LOB (`src/queue_mm/lob.py`)
- Exact integer price ticks (`tick_size = $0.01`, initial touch `10000 / 10001`, 6 multi-level depths per side, base top depth 12 lots).
- Background replenishment maintains a **1-tick spread** `[floor(V_t), floor(V_t) + 1]` bracketing latent fair value $V_t$, widening transiently to 2 ticks `[round(V_t) - 1, round(V_t) + 1]` only when $|V_t - \text{round}(V_t)| < 0.10$ ticks.
- Each active maker quote tracks exact `(q_ahead, qty, q_behind)` satisfying the invariant `q_ahead + q_behind == bg_depth(price)` on every event.
- Background passive arrivals join `q_behind`; background cancellations sample without replacement across `(q_ahead, q_behind)` (exact **Hypergeometric** when `front_bias == 0`, with optional front-of-queue bias during fast stale-quote pulls); aggressive market orders match strictly `q_ahead -> maker -> q_behind` across price levels.
- Cancelling and re-quoting—even at the identical tick—resets `q_ahead = bg_depth(price)` and `q_behind = 0`. Both cancel/replaces (`cancel_replace_count`) and pure quote pulls (`cancel_count`) are tracked and reported alongside `total_cancel_count`.
- Passive orders use display-price sliding (`post_only=True`): a delayed limit order that would cross on arrival slides to 1 tick inside the opposite best and joins the back of that queue.

### 1.2 Bivariate Hawkes Flow, Informed Sweeps, Latency & Exact CRN (`hawkes.py`, `simulator.py`)
- Aggressive buy/sell flow follows an exponential bivariate Hawkes process simulated via exact Ogata thinning:
  $$\lambda_b(t) = \mu_b + \alpha_s R_b(t) + \alpha_c R_s(t), \qquad \lambda_s(t) = \mu_s + \alpha_c R_b(t) + \alpha_s R_s(t),$$
  with $\rho = (\alpha_s + \alpha_c)/\beta < 1$, $\alpha_s / (\alpha_s + \alpha_c) = 0.88$, $\beta = 1.6\,\text{s}^{-1}$, and exact stationary intensity per side $\bar{\lambda} = \mu / (1 - \rho) = 1.60\,\text{s}^{-1}$.
- Analytical verification in `tests/test_hawkes.py` confirms:
  1. Empirical arrival rate matches $\mu / (1 - \rho)$ across $\rho \in \{0.0, 0.3, 0.6, 0.8\}$.
  2. Positive decaying lag-1 / lag-2 trade-sign autocorrelation and count overdispersion ($\text{Fano} > 1$) for $\rho > 0$ vs $\text{ACF}(1) \approx 0, \text{Fano} \approx 1$ for Poisson.
  3. Exact time-rescaling theorem: both total compensator increments and per-side bivariate buy/sell compensator increments pass one-sample Kolmogorov–Smirnov tests against $\text{Exp}(1)$.
- Latent fair value $V_t$ evolves via diffusion ($\sigma_V = 0.16$ ticks/$\sqrt{\text{s}}$), mild permanent aggressive-flow impact ($0.030$ ticks/lot), plus Poisson information jumps ($\lambda_J = 0.12\,\text{s}^{-1}$, jump magnitude $1.8$–$3.2$ ticks). Each jump prompts fast background LPs to thin stale depth on the attacked side (shifting OBI while leaving the touch mid initially intact) followed 8–16 ms later by a 3–5 child informed sweep (mean 28 ms inter-child spacing).
- **Strict causality & information boundary**:
  - Quoting policies observe *only* public LOB state (touch prices, depths, OBI, microprice), public trade-tape-derived online Hawkes intensities $(\hat{\lambda}_b, \hat{\lambda}_s)$, and their own inventory/queue state—never $V_t$.
  - Every aggressive trade print (benign or toxic) excites `OnlineHawkesTracker` with identical public `weight = 1.0`.
  - Policies wake on `_EVT_INFO_JUMP` *only* when a public background cancellation actually modifies the displayed book.
  - Dedicated deterministic sub-RNG streams (`rng_exog`, `rng_diff`, `rng_book`) isolate exogenous arrivals, jumps, sweeps, and fair-value diffusion from endogenous maker actions so paired CRN paths share the exact same latent fair-value trajectory across all policies and latencies.

### 1.3 Exact P&L & Markout Attribution (`src/queue_mm/accounting.py`)
For fills $k = 1, \dots, N$ with direction $s_k \in \{+1, -1\}$, quantity $q_k$, fill price $p_k$, pre-trade mid $m_k$, fee $f_k$, terminal mid $m_T = m(T)$, and markout horizon $\tau \in \{1\text{s}, 5\text{s}, 30\text{s}\}$ with $m_k^{(\tau)} = m(\min(t_k + \tau, T))$:

$$\Pi_{\text{total}} = C_T + I_T m_T = \underbrace{\sum_k s_k q_k (m_k - p_k)}_{\text{Gross Spread Capture}} + \underbrace{\sum_k s_k q_k (m_k^{(\tau)} - m_k)}_{\text{Adverse Selection }(\tau)} + \underbrace{\sum_k s_k q_k (m_T - m_k^{(\tau)})}_{\text{Inventory Drift MTM }(\tau)} + \underbrace{\sum_k (-f_k)}_{\text{Net Fees / Rebates}}.$$

Using Shewchuk full-precision summation (`math.fsum`), this conservation identity is asserted to `< 1e-12` on **100% of simulated paths** (observed maximum error across all 11,600 paths: `4.12e-13`).

---

## 2. Experiment 1: Curing the Naive-LOB Trap

**Setup**: Baseline clustered 1-tick-spread regime ($\rho = 0.60$, $\bar{\lambda} = 1.60$/s/side, informed sweeps active, maker latency $\delta = 5$ ms, maker rebate $-\$0.0001$/lot, $T = 100$ s, $n = 400$ exact-CRN paired paths). `obi-skew`, `hawkes-toxic`, and `queue-aware-full` form a strictly nested ablation sharing identical base OBI and spread parameters.

| Policy | Mean P&L ($\pm 95\%$ CI) | Ann. Sharpe | % Losing | Gross Spread | Adv. Sel. (5s) | Inv. Drift (5s) | Net Fees | Net 5s Edge (ticks/lot) | Inv. SD | Toxic Fill % | Cancel/Rep | Total Cancels |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `naive-fixed` | $-\$0.1093 \pm 0.1000$ | $-1.70$ | 44.8% | $+\$0.7549$ | $-\$0.9374$ | $+\$0.0589$ | $+\$0.0145$ | $-0.128$ | 5.60 | 20.0% | 54 | 54 |
| `as-textbook` | $-\$0.0326 \pm 0.0104$ | $-4.89$ | 61.3% | $+\$0.4840$ | $-\$0.5273$ | $+\$0.0023$ | $+\$0.0084$ | $-0.059$ | 0.99 | 18.6% | 110 | 110 |
| `obi-skew` | $+\$0.0807 \pm 0.0110$ | $+11.44$ | 23.8% | $+\$0.3019$ | $-\$0.2395$ | $+\$0.0131$ | $+\$0.0052$ | $+0.112$ | 1.09 | 17.7% | 363 | 363 |
| `hawkes-toxic` | $+\$0.0674 \pm 0.0099$ | $+10.64$ | 26.0% | $+\$0.2385$ | $-\$0.1864$ | $+\$0.0112$ | $+\$0.0041$ | $+0.115$ | 0.97 | 16.1% | 374 | 392 |
| **`queue-aware-full`** | **$+\$0.0778 \pm 0.0109$** | **$+11.06$** | **22.5%** | **$+\$0.2471$** | **$-\$0.1857$** | **$+\$0.0122$** | **$+\$0.0042$** | **$+0.138$** | **1.06** | **17.5%** | **266** | **284** |

![Experiment 1: Policy Comparison and Exact P&L Decomposition](results/figures/fig1_naive_lob_trap.png)

**Key Takeaways**:
- `naive-fixed` captures the largest raw spread ($+\$0.7549$, $0.522$ ticks/lot—matching the 1-tick spread) but surrenders $-\$0.9374$ in 5s adverse selection and suffers massive unhedged inventory swings (`InvSD = 5.60`, `P99 |I| = 41.0` lots, 5% CVaR $= -\$3.219$).
- `as-textbook` tightly controls inventory variance via reservation-price skew (`InvSD = 0.99`, `P99 |I| = 5.0`), yet because it reads only the displayed mid-price on a 1-tick FIFO book, adverse selection ($-\$0.5273$) still exceeds gross spread ($+\$0.4840$), yielding negative net edge ($-0.059$ ticks/lot) and **61.3% losing sessions**.
- `obi-skew` reacts to fast-LP thinning before the mid-price moves, flipping net 5s edge strongly positive ($+0.112$ ticks/lot, Sharpe $+11.44$), at the cost of **363 cancellations/session** and higher inventory tail (`P99 |I| = 6.0`).
- `hawkes-toxic` layers directional online public Hawkes widening and acute-burst pulling on top of `obi-skew`: it cuts toxic fill share to the lowest level (**16.1%**), tightens 5% CVaR ($-\$0.153$ vs $-\$0.173$), and reduces `P99 |I|` to $4.0$ lots, while sacrificing some benign volume during moderate bursts (`TotC = 392`, including 18 pure pulls).
- `queue-aware-full` recovers queue priority via state-dependent sticky-queue hysteresis (holding front-of-queue position during benign OBI noise, dropping hysteresis immediately under directional OBI/Hawkes/inventory pressure): it cuts total cancellations by **28% vs `hawkes-toxic`** ($392 \to 284$) and **22% vs `obi-skew`** ($363 \to 284$), achieves the **highest per-fill 5s net edge** (**$+0.138$ ticks/lot**, $+23\%$ over `obi-skew`), **lowest losing-session rate** (**22.5%**), and matches `obi-skew`'s mean P&L within 1 SE while dominating under severe Hawkes clustering (Exp 4).

---

## 3. Experiment 2: The Cancel-vs-Queue-Priority Tradeoff

**Setup**: Sweep re-quote hysteresis $h \in \{0.00, 0.15, 0.25, 0.50, 1.00, 2.00\}$ ticks on the sticky-queue policy (emergency override and front-queue bonus disabled so $h$ cleanly governs quote stickiness; $n = 400$ exact-CRN paired paths).

| Hysteresis $h$ (ticks) | Mean P&L ($\pm 95\%$ CI) | Ann. Sharpe | Gross Spread | Adv. Sel. (5s) | Benign Vol. (lots) | Toxic Fill % | Cancel/Rep | Net 5s Edge (ticks/lot) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `0.00` | $+\$0.0590 \pm 0.0100$ | $+9.14$ | $+\$0.2449$ | $-\$0.1931$ | 35.4 | 16.4% | 411 | $+0.117$ |
| **`0.15`** | **$+\$0.0696 \pm 0.0114$** | **$+9.50$** | **$+\$0.2897$** | **$-\$0.2286$** | **40.8** | **17.8%** | **245** | **$+0.118$** |
| `0.25` | $+\$0.0603 \pm 0.0118$ | $+7.96$ | $+\$0.2995$ | $-\$0.2485$ | 40.8 | 19.5% | 195 | $+0.094$ |
| `0.50` | $+\$0.0435 \pm 0.0135$ | $+5.01$ | $+\$0.2920$ | $-\$0.2575$ | 36.5 | 23.3% | 122 | $+0.066$ |
| `1.00` | $+\$0.0208 \pm 0.0163$ | $+1.98$ | $+\$0.3007$ | $-\$0.2895$ | 35.6 | 26.4% | 60 | $+0.020$ |
| `2.00` | $-\$0.0175 \pm 0.0216$ | $-1.26$ | $+\$0.2658$ | $-\$0.3079$ | 27.5 | 34.3% | 21 | $-0.099$ |

![Experiment 2: Cancel-vs-Queue-Priority Hysteresis Tradeoff](results/figures/fig2_cancel_vs_queue_tradeoff.png)

**Mechanism**:
- **Left tail ($h = 0.00$, Queue Churn Trap)**: Micro-fluctuations in benign OBI trigger **411 cancel/replaces per session**, repeatedly resetting resting orders to `q_ahead = bg_depth`. Although toxic share is lowest (16.4%), benign fills drop to $35.4$ lots and gross spread falls to $+\$0.2449$, pulling Sharpe down to $+9.14$.
- **Interior optimum ($h = 0.15$ ticks, ~30% of the 0.50-tick half-spread)**: Cuts cancel/replace churn by **40%** ($411 \to 245$), retains front-of-queue priority during benign noise (**+15.3%** more benign fills to $40.8$ lots, Gross Spread $+\$0.2897$), and achieves peak P&L (**$+\$0.0696$**), peak net 5s edge (**$+0.118$ ticks/lot**), and peak Sharpe (**$+9.50$**).
- **Right tail ($h = 2.00$, Stale-Quote Pick-Off)**: Cancels plunge to 21/session, leaving front-of-queue quotes exposed through multi-tick fair-value shifts. Toxic fill share more than doubles to **34.3%**, 5s adverse selection ($-\$0.3079$) overwhelms spread capture ($+\$0.2658$), and Sharpe flips negative (**$-1.26$**).

---

## 4. Experiment 3: Latency & Post-Fill Adverse-Selection Markout Curve

**Setup**: Sweep maker cancel/replace propagation latency $\delta \in \{0, 5, 20, 50, 100, 250\}$ ms on `queue-aware-full` ($n = 400$ exact-CRN paired paths).

| Latency $\delta$ (ms) | Mean P&L ($\pm 95\%$ CI) | Ann. Sharpe | Toxic Fill % | MO(0s) | MO(0.1s) | MO(1s) | MO(5s) | MO(30s) | Net 5s Edge (ticks/lot) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `0 ms` | $+\$0.0734 \pm 0.0106$ | $+10.79$ | 14.3% | $-0.170$ | $-0.313$ | $-0.381$ | $-0.399$ | $-0.423$ | $+0.192$ |
| `5 ms` | $+\$0.0653 \pm 0.0113$ | $+8.98$ | 17.5% | $-0.219$ | $-0.371$ | $-0.430$ | $-0.447$ | $-0.447$ | $+0.147$ |
| `20 ms` | $-\$0.0155 \pm 0.0128$ | $-1.88$ | 25.5% | $-0.284$ | $-0.524$ | $-0.594$ | $-0.615$ | $-0.621$ | $-0.027$ |
| `50 ms` | $-\$0.0515 \pm 0.0134$ | $-5.99$ | 28.7% | $-0.325$ | $-0.593$ | $-0.659$ | $-0.683$ | $-0.697$ | $-0.107$ |
| `100 ms` | $-\$0.0627 \pm 0.0139$ | $-7.01$ | 28.5% | $-0.331$ | $-0.609$ | $-0.693$ | $-0.710$ | $-0.731$ | $-0.143$ |
| `250 ms` | $-\$0.0785 \pm 0.0138$ | $-8.83$ | 27.6% | $-0.361$ | $-0.652$ | $-0.742$ | $-0.772$ | $-0.789$ | $-0.209$ |

![Experiment 3: Latency Toxicity and Post-Fill Markout Curves](results/figures/fig3_latency_markout_curve.png)

**Key Takeaways**:
- Over **83% of total 30s adverse selection** materializes inside the first **$0.5$ seconds** post-fill across every latency tier, matching empirical electronic-market markout profiles.
- Because initial informed child orders arrive 8–16 ms after a jump (followed by child waves every ~28 ms), a maker with $\delta \le 5$ ms routinely cancels *between* the OBI/first-print signal and the full level sweep (MO5 $= -0.399$ to $-0.447$ ticks, comfortably above the $-0.58$-tick mean gross spread break-even).
- Once latency reaches **$20$ ms**, defensive cancels arrive *after* the toxic sweep has already cleared the level; the 5s markout plunges past $-0.58$ ticks ($-0.615$ ticks at 20 ms, $-0.772$ ticks at 250 ms), toxic fill share jumps from 14.3% to 28.7%, and the **exact same quoting intelligence** flips from **Sharpe $+10.79$ to $-8.83$**.

---

## 5. Experiment 4: Hawkes Clustering Stress Test

**Setup**: Sweep branching ratio $\rho \in \{0.0, 0.3, 0.6, 0.8\}$ while fixing the analytical stationary arrival rate $\bar{\lambda} = \mu/(1-\rho) = 1.60$/s/side ($\mu(\rho) = 1.60(1-\rho)$), isolating pure order-flow clustering from volume ($n = 400$ exact-CRN paired paths).

### Hawkes Regime Diagnostics (6,000s verification per regime)
| $\rho$ | $\mu$/side | Analytical $\bar{\lambda}$ | Empirical $\hat{\lambda}$ | Lag-1 Sign ACF | Lag-2 Sign ACF | 5s Fano Factor |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `0.0` (Poisson) | 1.60 | 1.60/s | 1.61/s | $+0.000$ | $-0.003$ | 0.99 |
| `0.3` | 1.12 | 1.60/s | 1.60/s | $+0.083$ | $+0.069$ | 1.73 |
| `0.6` | 0.64 | 1.60/s | 1.59/s | $+0.185$ | $+0.153$ | 4.30 |
| `0.8` | 0.32 | 1.60/s | 1.63/s | $+0.256$ | $+0.208$ | 13.55 |

### Tail Risk & Performance Comparison Across Clustering Regimes
| $\rho$ | Policy | Mean P&L | Ann. Sharpe | Inv. SD | P95 max $|I_t|$ | P99 max $|I_t|$ | 5% Session CVaR |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `0.0` | `as-textbook` | $+\$0.0326$ | $+5.47$ | 0.92 | 4.0 | 4.0 | $-\$0.187$ |
| `0.0` | `obi-skew` | $+\$0.1226$ | $+18.44$ | 0.99 | 4.0 | 5.0 | $-\$0.129$ |
| `0.0` | **`queue-aware-full`** | **$+\$0.1354$** | **$+17.70$** | **1.16** | **4.0** | **5.0** | **$-\$0.159$** |
| `0.3` | `as-textbook` | $+\$0.0122$ | $+1.85$ | 0.94 | 4.0 | 5.0 | $-\$0.243$ |
| `0.3` | `obi-skew` | $+\$0.1013$ | $+14.14$ | 1.02 | 4.0 | 5.0 | $-\$0.168$ |
| `0.3` | **`queue-aware-full`** | **$+\$0.1030$** | **$+13.09$** | **1.13** | **4.0** | **4.0** | **$-\$0.195$** |
| `0.6` | `as-textbook` | $-\$0.0350$ | $-5.04$ | 0.99 | 4.0 | 5.0 | $-\$0.276$ |
| `0.6` | `obi-skew` | $+\$0.0705$ | $+9.22$ | 1.08 | 5.0 | 6.0 | $-\$0.217$ |
| `0.6` | **`queue-aware-full`** | **$+\$0.0710$** | **$+9.80$** | **1.06** | **4.0** | **4.0** | **$-\$0.184$** |
| `0.8` | `as-textbook` | $-\$0.0663$ | $-8.22$ | 1.07 | 5.0 | 6.0 | $-\$0.344$ |
| `0.8` | `obi-skew` | $+\$0.0441$ | $+5.06$ | 1.18 | 6.0 | 7.0 | $-\$0.247$ |
| `0.8` | **`queue-aware-full`** | **$+\$0.0506$** | **$+6.15$** | **1.10** | **5.0** | **6.0** | **$-\$0.237$** |

![Experiment 4: Hawkes Clustering Stress Test](results/figures/fig4_hawkes_clustering_stress.png)

**Key Takeaways**:
- Under pure Poisson flow ($\rho = 0.0$), `as-textbook` looks deceptively healthy (P&L $+\$0.0326$, Sharpe $+5.47$, 5% CVaR $-\$0.187$)—illustrating why Poisson-only LOB backtests routinely overstate real-world market-making stability.
- As clustering intensifies to $\rho = 0.8$ (Fano factor $13.55\times$, lag-1 sign autocorrelation $+0.256$) at **zero change in average trading volume**, sustained one-sided bursts overwhelm Poisson-calibrated skew: `as-textbook` 5% CVaR worsens **+84%** ($-\$0.187 \to -\$0.344$), P99 max $|I_t|$ expands from $4.0 \to 6.0$ lots, and Sharpe collapses from $+5.47$ to **$-8.22$**.
- Even `obi-skew` without online Hawkes defense sees P99 max inventory expand from $5.0 \to 7.0$ lots, 5% CVaR worsen **+91%** ($-\$0.129 \to -\$0.247$), and Sharpe drop from $+18.44 \to +5.06$.
- `queue-aware-full` leads mean P&L across **all four** regimes, transitions smoothly from sticky-queue spread harvesting at $\rho = 0.0$ ($+\$0.1354$) to defensive Hawkes widening and inventory capping under clustering—achieving the highest Sharpe ($+9.80$ at $\rho = 0.6$, $+6.15$ at $\rho = 0.8$), lower P99 inventory ($4.0$ at $\rho = 0.6$, $6.0$ at $\rho = 0.8$), and tightest 5% CVaR ($-\$0.184$ at $\rho = 0.6$, $-\$0.237$ at $\rho = 0.8$, **31% tighter** than `as-textbook`).

---

## 6. Reproducibility

All results and figures are deterministically reproducible from `SeedSequence` master seed `20261218`:

```bash
python -m pytest
ruff check src tests scripts
python scripts/run_experiments.py --paths 400 --seed 20261218 --out results
python scripts/generate_figures.py --results-dir results --figures-dir results/figures
```
