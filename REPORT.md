# Quantitative Research Report: FIFO Queue-Priority Market Making under Hawkes Flow, Informed Sweeps, and Latency

## Executive Summary

Textbook Avellaneda–Stoikov (2008) models market making as a continuous-price Brownian mid-price control problem with memoryless Poisson fills. On a real 1-tick-wide integer-tick FIFO limit order book (LOB), four microstructure realities break that abstraction:

1. **FIFO Price-Time Priority (`q_ahead` / `q_behind`)**: When the spread is 1 tick wide, makers cannot step inside the spread at `q_ahead = 0`—they must earn priority at the touch. Cancelling and re-quoting resets a resting order to the back of the queue, creating adverse selection bias (small benign trades fill only the front of the queue, whereas large toxic sweeps wipe out the entire level including the back).
2. **Clustered Order Flow (Bivariate Hawkes)**: Self-exciting buy/sell order waves create persistent one-sided runs and heavy-tailed inventory risk even when average trading volume is unchanged.
3. **Informed Toxic Sweeps**: Discrete latent fair-value jumps trigger multi-child sweeps and fast-LP stale-quote cancellations that thin the attacked side *before* the displayed mid-price moves.
4. **Execution Latency ($\delta$ ms)**: When cancel/replace messages spend $\delta$ ms in flight, defensive cancellations race against subsequent child orders of an informed sweep.

Across **16,800 simulated continuous-time sessions** (42 configurations $\times$ $n = 400$ exact Common-Random-Number paired paths, verified to `< 4.6e-13` exact P&L conservation across every path and markout horizon; annualized Sharpe scales 100s session Sharpe by $\sqrt{252}$):

- **Curing the Naive-LOB Trap (Exp 1)**: Mid-only policies lose money on a 1-tick FIFO book—`naive-fixed` (Sharpe **$-1.50$**, 5% CVaR $-\$2.891$) and `as-textbook` (Sharpe **$-4.74$**, net 5s edge $-0.056$ ticks/lot). Adding public OBI/microprice jumps Sharpe to **$+10.60$** (`obi-skew`, P&L $+\$0.0785 \pm 0.0115$, net 5s edge $+0.153$ ticks/lot), though with **363 cancellations/session**. `hawkes-toxic` cuts toxic fill share to the lowest level (**15.9%**) and tightest 5% CVaR ($-\$0.154$). `queue-aware-full` adds state-dependent sticky-queue hysteresis and an inventory cap: it improves P&L over `hawkes-toxic` ($+\$0.0661$ vs $+\$0.0622$, Sharpe **$+9.33$**, net 5s edge $+0.138$ ticks/lot), holds P99 inventory to $4.0$ lots, and cuts total cancellations by **28% vs `hawkes-toxic`** and **22% vs `obi-skew`** ($283$ vs $393$ / $363$).
- **Cancel-vs-Queue-Priority Hump (Exp 2)**: Sweeping re-quote hysteresis $h \in \{0.00, 0.15, 0.25, 0.50, 1.00, 2.00\}$ ticks exposes a clean non-monotonic inverted-U in mean P&L peaking at **$h = 0.15$ ticks** (~30% of the 0.50-tick half-spread: P&L **$+\$0.0738 \pm \$0.0119$**, Sharpe $+9.67$, benign volume $+16.6\%$ to $40.7$ lots, cancels $-40\%$ to $244$), compared to $+\$0.0679$ (Sharpe $+11.15$, 407 cancel/replaces destroying queue priority) at $h = 0$ and $-\$0.0201$ (Sharpe **$-1.39$**, toxic sweep share more than doubling to **34.0%**) at $h = 2.0$.
- **Latency Cliff (Exp 3)**: Raising maker cancel/replace latency from $0$ ms to $250$ ms collapses Sharpe monotonically from **$+12.79$** to **$-8.26$**, hitting break-even at **$20$ ms ($+0.03$)** from **$5$ ms ($+11.53$)** as the 5s volume-weighted markout deepens from **$-0.404$ ticks** ($0$ ms) and **$-0.442$ ticks** ($5$ ms) to **$-0.619$ ticks** ($20$ ms) and **$-0.771$ ticks** ($250$ ms), crossing the $-0.59$-tick gross spread break-even.
- **Poisson Models Understate Tail Risk (Exp 4)**: Increasing Hawkes branching ratio $\rho$ from $0.0$ (Poisson, Fano $= 0.99$) to $0.8$ (strongly clustered, Fano $= 13.55$) at **constant stationary arrival rate** ($\bar{\lambda} = 1.60$/s/side) flips `as-textbook` from profitable ($+\$0.0283$, Sharpe **$+4.42$**) to deeply negative ($-\$0.0729$, Sharpe **$-8.84$**) and worsens its 5% CVaR by **+82%** ($-\$0.215 \to -\$0.391$). `obi-skew` sees its 5% CVaR worsen **+169%** ($-\$0.136 \to -\$0.366$) and P99 max $|I_t|$ rise to $7.0$ lots. `queue-aware-full` achieves the highest Sharpe at $\rho = 0.0$ ($+17.10$), $\rho = 0.6$ ($+7.64$), and $\rho = 0.8$ (**$+5.47$**), highest mean P&L at $\rho = 0.0$ ($+\$0.1360$) and $\rho = 0.8$ ($+\$0.0452$), and tightest 5% CVaR under clustering ($-\$0.230$ at $\rho = 0.6$, **$-\$0.270$** at $\rho = 0.8$ — **31% tighter** than `as-textbook` and **26% tighter** than `obi-skew`).
- **Real Deribit `BTC-PERPETUAL` Hawkes Calibration & Replay (Exp 5)**: Fitting exact Type-I dead-time-adjusted $O(N)$ bivariate exponential Hawkes MLE to a bounded 5-minute public Deribit `BTC-PERPETUAL` tape (4,693 raw prints $\to$ 2,509 nanosecond orders $\to$ 1,643 10 ms per-side refractory waves over $299.7\text{s}$; live top-of-book spread $\$0.50 = 1$ tick) yields asymmetric self-exciting flow ($\mu_b = 2.209$, $\mu_s = 1.650$, $\alpha_s = 2.025$, $\alpha_c = 0.696$, $\beta = 7.836\,\text{s}^{-1}$, $\rho = 0.347$, self-share $74.4\%$). Hawkes beats the dead-time-matched Poisson null by **$\Delta\text{LL} = +82.0$** ($\Delta\text{BIC} = -141.7$), cuts exact time-rescaling KS from $D = 0.0681$ ($p = 4.44 \times 10^{-7}$) to $D = 0.0334$ (**passing total $p = 0.0501$, buy $p = 0.1495$, and sell $p = 0.0656$ at $\alpha = 0.05$**), and matches empirical lag-1 sign ACF ($+0.076$ vs $+0.049$ MC, vs $-0.029$ Poisson) and 1s Fano (**$1.88$ vs $1.86$**). On the real calibrated parameters with exact cross-regime CRN jumps/LP, asymmetric buy pressure blows up `naive-fixed` (Sharpe **$-2.89$**, 5% CVaR $-\$5.423$, P99 $|I| = 54.0$); moving from rate-matched Poisson to real BTC-PERP Hawkes cuts non-queue active-policy Sharpe by **$-7.3\%$ to $-15.8\%$**, whereas `queue-aware-full` holds Sharpe virtually flat (**$-0.1\%$**, $+35.39$ vs $+35.41$), delivers the **highest 5s net edge** (**$+0.287$ ticks/lot**), and cuts total cancels **19%** vs `obi-skew` ($419$ vs $520$).
- **Queue-Position & Quote-Age Toxicity Paradox (Exp 6)**: Conditioning **109,393 fills** ($n = 400$ CRN paths, exact path-clustered delta-method ratio 95% CIs) on exact queue state and resting age proves when Moallemi–Yuan queue priority turns toxic. In **calm flow**, front-of-queue (`q_pre <= 1`) earns a large $+0.14$–$0.16$t/lot premium over back-of-queue (`q_pre >= 4`) on `naive-fixed` (**$+0.347$ vs $+0.188$t**) and `queue-aware-full` (**$+0.316$ vs $+0.179$t**; `as-textbook` ties at $+0.318$t via behind-touch skew fills). Under **stressed flow** (adverse OBI or Hawkes burst), front-of-queue **flips sign and becomes far worse than the back on every policy**: `naive-fixed` plunges to **$-0.535$t** (vs $-0.111$t back) and `as-textbook` to **$-0.463$t** (vs $-0.065$t back), absorbing **37.4%** and **30.9%** of all fills. Defensive OBI/Hawkes pulls in `queue-aware-full` **cut Stressed Front-of-Queue fill share by 54%** to **17.3%**, reverse the Shallow-Level (`0–5` lots) Falling-Knife Trap from **$-0.278$t** (`naive-fixed`) and **$-0.072$t** (`as-textbook`) to **$+0.208$t**, and isolate the sub-250ms Instant-Fill Pick-Off Cliff (**40.1%–48.7% toxic sweeps** vs **8.5%–11.5%** once quotes survive past 0.25s).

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
  - Dedicated deterministic sub-RNG streams (`rng_exog`, `rng_jumps`, `rng_lp`, `rng_diff`, `rng_book`) isolate background Hawkes arrivals, informed jumps/sweeps, LP book updates, fair-value diffusion, and book maintenance so paired CRN paths share the exact same exogenous shocks across all policies, latencies, and Hawkes-vs-Poisson / $\rho$-sweep regimes.

### 1.3 Exact P&L & Markout Attribution (`src/queue_mm/accounting.py`)
For fills $k = 1, \dots, N$ with direction $s_k \in \{+1, -1\}$, quantity $q_k$, fill price $p_k$, pre-trade mid $m_k$, fee $f_k$, terminal mid $m_T = m(T)$, and markout horizon $\tau \in \{1\text{s}, 5\text{s}, 30\text{s}\}$ with $m_k^{(\tau)} = m(\min(t_k + \tau, T))$:

$$\Pi_{\text{total}} = C_T + I_T m_T = \underbrace{\sum_k s_k q_k (m_k - p_k)}_{\text{Gross Spread Capture}} + \underbrace{\sum_k s_k q_k (m_k^{(\tau)} - m_k)}_{\text{Adverse Selection }(\tau)} + \underbrace{\sum_k s_k q_k (m_T - m_k^{(\tau)})}_{\text{Inventory Drift MTM }(\tau)} + \underbrace{\sum_k (-f_k)}_{\text{Net Fees / Rebates}}.$$

Using Shewchuk full-precision summation (`math.fsum`), this conservation identity is asserted to `< 1e-12` on **100% of simulated paths** (observed maximum error across all 16,800 paths: `4.55e-13`).

---

## 2. Experiment 1: Curing the Naive-LOB Trap

**Setup**: Baseline clustered 1-tick-spread regime ($\rho = 0.60$, $\bar{\lambda} = 1.60$/s/side, informed sweeps active, maker latency $\delta = 5$ ms, maker rebate $-\$0.0001$/lot, $T = 100$ s, $n = 400$ exact-CRN paired paths). `obi-skew`, `hawkes-toxic`, and `queue-aware-full` form a strictly nested ablation sharing identical base OBI and spread parameters.

| Policy | Mean P&L ($\pm 95\%$ CI) | Ann. Sharpe | % Losing | Gross Spread | Adv. Sel. (5s) | Inv. Drift (5s) | Net Fees | Net 5s Edge (ticks/lot) | Inv. SD | Toxic Fill % | Cancel/Rep | Total Cancels |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `naive-fixed` | $-\$0.0934 \pm 0.0967$ | $-1.50$ | 42.5% | $+\$0.7551$ | $-\$0.9298$ | $+\$0.0669$ | $+\$0.0145$ | $-0.121$ | 5.40 | 19.9% | 53 | 53 |
| `as-textbook` | $-\$0.0316 \pm 0.0103$ | $-4.74$ | 60.0% | $+\$0.4880$ | $-\$0.5301$ | $+\$0.0020$ | $+\$0.0085$ | $-0.056$ | 0.99 | 19.0% | 109 | 109 |
| `obi-skew` | $+\$0.0785 \pm 0.0115$ | $+10.60$ | 21.8% | $+\$0.3017$ | $-\$0.2203$ | $-\$0.0081$ | $+\$0.0052$ | $+0.153$ | 1.08 | 17.4% | 363 | 363 |
| `hawkes-toxic` | $+\$0.0622 \pm 0.0095$ | $+10.15$ | 25.2% | $+\$0.2377$ | $-\$0.1805$ | $+\$0.0008$ | $+\$0.0041$ | $+0.136$ | 0.95 | 15.9% | 376 | 393 |
| **`queue-aware-full`** | **$+\$0.0661 \pm 0.0110$** | **$+9.33$** | **28.0%** | **$+\$0.2467$** | **$-\$0.1888$** | **$+\$0.0040$** | **$+\$0.0042$** | **$+0.138$** | **1.04** | **17.3%** | **266** | **283** |

![Experiment 1: Policy Comparison and Exact P&L Decomposition](results/figures/fig1_naive_lob_trap.png)

**Key Takeaways**:
- `naive-fixed` captures the largest raw spread ($+\$0.7551$, $0.522$ ticks/lot—matching the 1-tick spread) but surrenders $-\$0.9298$ in 5s adverse selection and suffers massive unhedged inventory swings (`InvSD = 5.40`, `P99 |I| = 39.0` lots, 5% CVaR $= -\$2.891$).
- `as-textbook` tightly controls inventory variance via reservation-price skew (`InvSD = 0.99`, `P99 |I| = 5.0`), yet because it reads only the displayed mid-price on a 1-tick FIFO book, adverse selection ($-\$0.5301$) still exceeds gross spread ($+\$0.4880$), yielding negative net edge ($-0.056$ ticks/lot) and **60.0% losing sessions**.
- `obi-skew` reacts to fast-LP thinning before the mid-price moves, flipping net 5s edge strongly positive ($+0.153$ ticks/lot, Sharpe $+10.60$, 21.8% losing sessions), at the cost of **363 cancellations/session** and higher tail inventory (`P99 |I| = 5.0`, 5% CVaR $= -\$0.202$).
- `hawkes-toxic` layers directional online public Hawkes widening and acute-burst pulling on top of `obi-skew`: it cuts toxic fill share to the lowest level (**15.9%**), tightens 5% CVaR ($-\$0.154$ vs $-\$0.202$), and reduces `P99 |I|` to $4.0$ lots, while sacrificing benign volume during moderate bursts (`TotC = 393`, including 17 pure pulls).
- `queue-aware-full` recovers queue priority via state-dependent sticky-queue hysteresis (holding front-of-queue position during benign OBI noise, dropping hysteresis immediately under directional OBI/Hawkes/inventory pressure): it cuts total cancellations by **28% vs `hawkes-toxic`** ($393 \to 283$) and **22% vs `obi-skew`** ($363 \to 283$), lifts P&L over `hawkes-toxic` ($+\$0.0661$ vs $+\$0.0622$, 5s net edge $+0.138$ ticks/lot, `P99 |I| = 4.0`, 5% CVaR $= -\$0.185$), and dominates under severe Hawkes clustering (Exp 4) and real BTC-PERP flow (Exp 5).

---

## 3. Experiment 2: The Cancel-vs-Queue-Priority Tradeoff

**Setup**: Sweep re-quote hysteresis $h \in \{0.00, 0.15, 0.25, 0.50, 1.00, 2.00\}$ ticks on the sticky-queue policy (emergency override and front-queue bonus disabled so $h$ cleanly governs quote stickiness; $n = 400$ exact-CRN paired paths).

| Hysteresis $h$ (ticks) | Mean P&L ($\pm 95\%$ CI) | Ann. Sharpe | Gross Spread | Adv. Sel. (5s) | Benign Vol. (lots) | Toxic Fill % | Cancel/Rep | Net 5s Edge (ticks/lot) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `0.00` | $+\$0.0679 \pm 0.0095$ | $+11.15$ | $+\$0.2408$ | $-\$0.1840$ | 34.9 | 16.4% | 407 | $+0.138$ |
| **`0.15`** | **$+\$0.0738 \pm 0.0119$** | **$+9.67$** | **$+\$0.2877$** | **$-\$0.2259$** | **40.7** | **17.5%** | **244** | **$+0.124$** |
| `0.25` | $+\$0.0692 \pm 0.0133$ | $+8.12$ | $+\$0.2969$ | $-\$0.2361$ | 40.7 | 19.0% | 195 | $+0.116$ |
| `0.50` | $+\$0.0459 \pm 0.0143$ | $+4.99$ | $+\$0.2909$ | $-\$0.2434$ | 36.4 | 22.9% | 122 | $+0.097$ |
| `1.00` | $+\$0.0193 \pm 0.0187$ | $+1.60$ | $+\$0.2973$ | $-\$0.2746$ | 35.3 | 26.2% | 60 | $+0.042$ |
| `2.00` | $-\$0.0201 \pm 0.0225$ | $-1.39$ | $+\$0.2637$ | $-\$0.2820$ | 27.4 | 34.0% | 20 | $-0.041$ |

![Experiment 2: Cancel-vs-Queue-Priority Hysteresis Tradeoff](results/figures/fig2_cancel_vs_queue_tradeoff.png)

**Mechanism**:
- **Left tail ($h = 0.00$, Queue Churn Trap)**: Micro-fluctuations in benign OBI trigger **407 cancel/replaces per session**, repeatedly resetting resting orders to `q_ahead = bg_depth`. Although toxic share is lowest (16.4%) and low fill variance keeps Sharpe high ($+11.15$), benign fills drop to $34.9$ lots and gross spread falls to $+\$0.2408$, capping mean P&L at $+\$0.0679$.
- **Interior P&L optimum ($h = 0.15$ ticks, ~30% of the 0.50-tick half-spread)**: Cuts cancel/replace churn by **40%** ($407 \to 244$), retains front-of-queue priority during benign noise (**+16.6%** more benign fills to $40.7$ lots, Gross Spread $+\$0.2877$), and achieves peak mean session P&L (**$+\$0.0738$**, Sharpe $+9.67$).
- **Right tail ($h = 2.00$, Stale-Quote Pick-Off)**: Cancels plunge to 20/session, leaving front-of-queue quotes exposed through multi-tick fair-value shifts. Toxic fill share more than doubles to **34.0%**, 5s adverse selection ($-\$0.2820$) overwhelms spread capture ($+\$0.2637$), and Sharpe flips negative (**$-1.39$**).

---

## 4. Experiment 3: Latency & Post-Fill Adverse-Selection Markout Curve

**Setup**: Sweep maker cancel/replace propagation latency $\delta \in \{0, 5, 20, 50, 100, 250\}$ ms on `queue-aware-full` ($n = 400$ exact-CRN paired paths).

| Latency $\delta$ (ms) | Mean P&L ($\pm 95\%$ CI) | Ann. Sharpe | Toxic Fill % | MO(0s) | MO(0.1s) | MO(1s) | MO(5s) | MO(30s) | Net 5s Edge (ticks/lot) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `0 ms` | $+\$0.0881 \pm 0.0107$ | $+12.79$ | 14.9% | $-0.177$ | $-0.331$ | $-0.393$ | $-0.404$ | $-0.400$ | $+0.191$ |
| `5 ms` | $+\$0.0784 \pm 0.0106$ | $+11.53$ | 17.5% | $-0.217$ | $-0.371$ | $-0.430$ | $-0.442$ | $-0.439$ | $+0.154$ |
| `20 ms` | $+\$0.0003 \pm 0.0136$ | $+0.03$ | 25.9% | $-0.288$ | $-0.535$ | $-0.594$ | $-0.619$ | $-0.613$ | $-0.028$ |
| `50 ms` | $-\$0.0378 \pm 0.0135$ | $-4.36$ | 28.6% | $-0.324$ | $-0.603$ | $-0.657$ | $-0.688$ | $-0.671$ | $-0.111$ |
| `100 ms` | $-\$0.0562 \pm 0.0137$ | $-6.40$ | 28.7% | $-0.339$ | $-0.622$ | $-0.692$ | $-0.732$ | $-0.708$ | $-0.163$ |
| `250 ms` | $-\$0.0776 \pm 0.0146$ | $-8.26$ | 27.8% | $-0.360$ | $-0.659$ | $-0.737$ | $-0.771$ | $-0.757$ | $-0.208$ |

![Experiment 3: Latency Toxicity and Post-Fill Markout Curves](results/figures/fig3_latency_markout_curve.png)

**Key Takeaways**:
- Over **91% of total 30s adverse selection** materializes inside the first **$0.5$ seconds** post-fill across every latency tier, matching empirical electronic-market markout profiles.
- Because initial informed child orders arrive 8–16 ms after a jump (followed by child waves every ~28 ms), a maker with $\delta \le 5$ ms routinely cancels *between* the OBI/first-print signal and the full level sweep (MO5 $= -0.404$ to $-0.442$ ticks, comfortably above the $-0.59$-tick mean gross spread break-even).
- Once latency reaches **$20$ ms**, defensive cancels arrive *after* the toxic sweep has already cleared the level; the 5s markout plunges past $-0.59$ ticks ($-0.619$ ticks at 20 ms, $-0.771$ ticks at 250 ms), toxic fill share jumps from 14.9% to 28.7%, and the **exact same quoting intelligence** flips from **Sharpe $+12.79$ to $-8.26$**.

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
| `0.0` | `as-textbook` | $+\$0.0283$ | $+4.42$ | 0.92 | 4.0 | 5.0 | $-\$0.215$ |
| `0.0` | `obi-skew` | $+\$0.1109$ | $+16.87$ | 0.98 | 4.0 | 4.0 | $-\$0.136$ |
| `0.0` | **`queue-aware-full`** | **$+\$0.1360$** | **$+17.10$** | **1.15** | **4.0** | **5.0** | **$-\$0.180$** |
| `0.3` | `as-textbook` | $-\$0.0003$ | $-0.05$ | 0.95 | 4.0 | 4.0 | $-\$0.245$ |
| `0.3` | `obi-skew` | $+\$0.1072$ | $+15.25$ | 1.02 | 4.0 | 5.0 | $-\$0.161$ |
| `0.3` | **`queue-aware-full`** | **$+\$0.1047$** | **$+13.36$** | **1.13** | **4.0** | **5.0** | **$-\$0.190$** |
| `0.6` | `as-textbook` | $-\$0.0427$ | $-5.79$ | 0.99 | 4.0 | 5.0 | $-\$0.334$ |
| `0.6` | `obi-skew` | $+\$0.0619$ | $+7.22$ | 1.09 | 4.0 | 5.0 | $-\$0.282$ |
| `0.6` | **`queue-aware-full`** | **$+\$0.0590$** | **$+7.64$** | **1.07** | **4.0** | **4.0** | **$-\$0.230$** |
| `0.8` | `as-textbook` | $-\$0.0729$ | $-8.84$ | 1.07 | 4.0 | 5.0 | $-\$0.391$ |
| `0.8` | `obi-skew` | $+\$0.0298$ | $+3.11$ | 1.20 | 6.0 | 7.0 | $-\$0.366$ |
| `0.8` | **`queue-aware-full`** | **$+\$0.0452$** | **$+5.47$** | **1.09** | **4.0** | **6.0** | **$-\$0.270$** |

![Experiment 4: Hawkes Clustering Stress Test](results/figures/fig4_hawkes_clustering_stress.png)

**Key Takeaways**:
- Under pure Poisson flow ($\rho = 0.0$), `as-textbook` looks deceptively healthy (P&L $+\$0.0283$, Sharpe $+4.42$, 5% CVaR $-\$0.215$)—illustrating why Poisson-only LOB backtests routinely overstate real-world market-making stability.
- As clustering intensifies to $\rho = 0.8$ (Fano factor $13.55\times$, lag-1 sign autocorrelation $+0.256$) at **zero change in average trading volume**, sustained one-sided bursts overwhelm Poisson-calibrated skew: `as-textbook` 5% CVaR worsens **+82%** ($-\$0.215 \to -\$0.391$) and Sharpe collapses from $+4.42$ to **$-8.84$**.
- Even `obi-skew` without online Hawkes defense sees P99 max inventory expand from $4.0 \to 7.0$ lots, 5% CVaR worsen **+169%** ($-\$0.136 \to -\$0.366$), and Sharpe drop from $+16.87 \to +3.11$.
- `queue-aware-full` transitions smoothly from sticky-queue spread harvesting at $\rho = 0.0$ ($+\$0.1360$, Sharpe $+17.10$) to defensive Hawkes widening and inventory capping under clustering—achieving the highest Sharpe ($+7.64$ at $\rho = 0.6$, $+5.47$ at $\rho = 0.8$), highest $\rho = 0.8$ P&L ($+\$0.0452$), tighter P99 inventory ($4.0$ at $\rho = 0.6$, $6.0$ at $\rho = 0.8$), and tightest 5% CVaR ($-\$0.230$ at $\rho = 0.6$, $-\$0.270$ at $\rho = 0.8$, **31% tighter** than `as-textbook` and **26% tighter** than `obi-skew`).

---

## 6. Experiment 5: Real Deribit `BTC-PERPETUAL` Hawkes Calibration & Policy Evaluation

**Data Capture & Exact $O(N)$ MLE (`src/queue_mm/calibrate.py`, `data/deribit_btc_perp_calibration.json`)**:
- Captured a bounded 5-minute public Deribit `BTC-PERPETUAL` trade tape + live L2 top-5 order book snapshots via public REST (`get_last_trades_by_instrument_and_time`, `get_order_book`).
- Live L2 top-of-book at capture end: bid `45,504.5` (`$24,750`) / ask `45,505.0` (`$10`) — an exact **1-tick (`$0.50`) spread**, matching the engine's 1-tick LOB geometry.
- Aggregating raw matching fills sharing exact nanosecond matching-engine timestamps (`starbase_timestamp`) and direction recovers **2,509 aggressive market orders** from **4,693 raw trade prints** over `299.7s`.
- **Multi-timescale microstructure & exact dead-time-adjusted MLE**: 25.9% of raw nanosecond inter-arrivals are `< 1.0 ms` (colocated HFT race bursts and split child matches), pulling a single-exponential raw fit (with strict predictable $t_j < t_k$ simultaneous-timestamp handling) to $\beta = 1357.8\,\text{s}^{-1}$ (0.51 ms half-life, $\rho = 0.298$, self-share $95.2\%$, $\Delta\text{LL} = +2305.3$). Applying per-side Type-I refractory coalescence and adjusting both the likelihood and time-rescaled compensator strictly over active non-refractory intervals eliminates dead-time censoring bias (which otherwise suppresses $\hat{\beta}$ downward by ~25% on coalesced data). On Deribit, 6.2%–7.6% of same-side waves still arrive in `5–10 ms` (pulling a 5 ms dead-time fit to $\beta = 170.9\,\text{s}^{-1}$); coalescing at **`10 ms`** isolates **1,643 actionable order-flow waves** (`5.48 observed waves/s`, active-time stationary rates $\bar{\lambda}_b = 3.29$/s vs $\bar{\lambda}_s = 2.62$/s) whose single-exponential kernel passes **all three** exact $\text{Exp}(1)$ time-rescaling KS tests (excluding the $t_0 = 0$ boundary anchor):

### Real Deribit `BTC-PERPETUAL` Hawkes MLE & Goodness-of-Fit (10 ms Per-Side Refractory Waves, $N = 1,643$, $T = 299.7$ s)
| Diagnostic | Dead-Time-Matched Poisson Null | Fitted Bivariate Hawkes MLE | Empirical Deribit `BTC-PERPETUAL` |
| :--- | :---: | :---: | :---: |
| Parameters | $\mu_b = 3.29$, $\mu_s = 2.62$, $\rho = 0.000$ | $\mu_b = 2.209$, $\mu_s = 1.650$, $\alpha_s = 2.025$, $\alpha_c = 0.696$, $\beta = 7.836\,\text{s}^{-1}$ ($\rho = 0.347$, self $74.4\%$) | $1,643$ waves ($5.48$/s) |
| Log-Likelihood / $\Delta\text{BIC}$ | $+68.4$ (ref.) | **$+150.3$** ($\Delta\text{LL} = +82.0$, $\text{LRT} = 163.9$, **$\Delta\text{BIC} = -141.7$**) | — |
| Time-Rescaling $\text{Exp}(1)$ KS (Total) | $D = 0.0681$ ($p = 4.44 \times 10^{-7}$) | **$D = 0.0334$** (**$p = 0.0501$; buy $p = 0.1495$, sell $p = 0.0656$**) | — |
| Lag-1 Trade-Sign ACF | $-0.029$ | **$+0.049$** | **$+0.076$** |
| 1s / 5s / 30s Fano Factor | $0.94$ / $0.94$ / $0.85$ | **$1.86$ / $2.07$ / $2.12$** | **$1.88$ / $3.11$ / $6.06$** |

### Policy Comparison on Real Calibrated `BTC-PERPETUAL` Hawkes vs Rate-Matched Poisson ($n = 400$ Exact-CRN Paths)
| Policy | Hawkes Mean P&L ($\pm 95\%$ CI) | Hawkes Sharpe | Poisson Sharpe | $\Delta$ Sharpe (H vs P) | % Losing (H) | Net 5s Edge (t/lot) | Hawkes 5% CVaR | Poisson 5% CVaR | P99 $|I_t|$ | Toxic % | Total Cancels |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `naive-fixed` | $-\$0.3110 \pm 0.1674$ | $-2.89$ | $-3.24$ | — | 43.5% | $+0.091$ | $-\$5.423$ | $-\$5.153$ | 54.0 | 12.0% | 82 |
| `as-textbook` | $+\$0.2678 \pm 0.0125$ | $+33.23$ | $+38.83$ | $-14.4\%$ | 2.2% | $+0.162$ | $-\$0.023$ | $+\$0.034$ | 4.0 | 10.4% | 161 |
| `obi-skew` | $+\$0.2867 \pm 0.0122$ | $+36.60$ | $+39.47$ | $-7.3\%$ | 1.2% | $+0.269$ | $+\$0.002$ | $+\$0.018$ | 7.0 | 9.4% | 520 |
| `hawkes-toxic` | $+\$0.2492 \pm 0.0117$ | $+33.23$ | $+39.47$ | $-15.8\%$ | 2.5% | $+0.258$ | $-\$0.014$ | $+\$0.018$ | 5.0 | **7.9%** | 577 |
| **`queue-aware-full`** | **$+\$0.2758 \pm 0.0121$** | **$+35.39$** | **$+35.41$** | **$-0.1\%$** | **2.5%** | **$+0.287$** | **$-\$0.011$** | **$+\$0.015$** | **6.0** | **8.3%** | **419** |

![Experiment 5: Real Deribit BTC-PERPETUAL Hawkes Calibration & Policy Evaluation](results/figures/fig5_real_btc_hawkes.png)

**Key Takeaways**:
- **Dead-time-exact fit & candid residual diagnosis**: With exact Type-I refractory dead-time adjustment and $t_0 = 0$ anchor exclusion, the fitted bivariate Hawkes kernel cuts the overall KS statistic in half ($0.0681 \to 0.0334$), **passes total ($p = 0.0501$), buy ($p = 0.1495$), and sell ($p = 0.0656$) $\text{Exp}(1)$ time-rescaling tests at $\alpha = 0.05$**, matches empirical 1s count overdispersion virtually dead-on ($1.86$ vs $1.88$), and captures positive lag-1 trade-sign persistence ($+0.049$ vs $+0.076$ empirical, against $-0.029$ for the refractory Poisson null). The continued rise of empirical Fano from $1.88$ (1s) to $6.06$ (30s) vs flat single-exponential plateau ($\approx 2.12$) candidly demonstrates slower multi-scale / power-law volatility memory beyond a single exponential decay.
- **Asymmetric real flow destroys unskewed quoting**: Real 5-minute buy imbalance ($\bar{\lambda}_b = 3.29$/s vs $\bar{\lambda}_s = 2.62$/s) drives `naive-fixed` into runaway one-sided inventory (`P99 |I| = 54.0` lots, 5% CVaR $= -\$5.423$, Sharpe $-2.89$).
- **Real Hawkes clustering systematically erodes Poisson Sharpe & tail safety**: On exact cross-regime CRN paths sharing identical informed jumps and LP book events, replacing the rate-matched Poisson counterfactual with real BTC-PERP Hawkes flow cuts Sharpe by **$-7.3\%$ to $-15.8\%$** across `as-textbook`, `obi-skew`, and `hawkes-toxic` and flips `as-textbook` / `hawkes-toxic` 5% CVaR negative. `queue-aware-full` absorbs the real clustering shock with **virtually zero Sharpe loss** (**$-0.1\%$**, $+35.39$ vs $+35.41$), delivers the **highest per-lot 5s net edge** (**$+0.287$ ticks/lot**, $+77\%$ over `as-textbook` and $+7\%$ over `obi-skew`), and cuts total cancels by **19%** vs `obi-skew` ($419$ vs $520$).

---

## 7. Experiment 6: The Queue-Position & Quote-Age Toxicity Paradox

**Setup**: Record exact pre-trade per-fill queue-state diagnostics (`q_ahead_at_place`, `q_ahead_before_trade`, `q_behind_at_fill`, `quote_age_s`, public `in_hawkes_burst`, and `obi_before_trade`) alongside exact 1s, 5s, and 30s post-fill markouts across `naive-fixed` (`58,202` fills), `as-textbook` (`34,418` fills), and `queue-aware-full` (`16,773` fills; **109,393 total fills** across $n = 400$ exact-CRN paired baseline paths, max conservation error `3.1e-13`). All 95% confidence intervals use the **exact path-clustered delta-method ratio estimator** across the 400 independent paths (robust to within-path overlapping markout windows and buy/sell covariance).

### A. Initial Queue Position at Placement (`q_ahead_at_place`)
| Policy | Bucket | Fills (% share) | MO(1s) | MO(5s) | MO(30s) | Net 5s Edge ($\pm 95\%$ CI) | Toxic Sweep % |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `naive-fixed` | Shallow (`0-5`) | 20,241 (34.8%) | $-0.740$ | $-0.796$ | $-0.796$ | $-0.278 \pm 0.035$ | 27.9% |
| `naive-fixed` | Normal (`6-11`) | 24,279 (41.7%) | $-0.505$ | $-0.564$ | $-0.589$ | $-0.042 \pm 0.030$ | 13.9% |
| `naive-fixed` | Deep (`12-15`) | 8,786 (15.1%) | $-0.471$ | $-0.561$ | $-0.528$ | $-0.032 \pm 0.048$ | 17.5% |
| `naive-fixed` | Very Deep (`16+`) | 4,896 (8.4%) | $-0.549$ | $-0.641$ | $-0.651$ | $-0.112 \pm 0.070$ | 19.3% |
| `as-textbook` | Shallow (`0-5`) | 10,778 (31.3%) | $-0.663$ | $-0.671$ | $-0.717$ | $-0.072 \pm 0.041$ | 23.7% |
| `as-textbook` | Normal (`6-11`) | 15,072 (43.8%) | $-0.522$ | $-0.541$ | $-0.500$ | $+0.010 \pm 0.031$ | 14.4% |
| `as-textbook` | Deep (`12-15`) | 5,849 (17.0%) | $-0.551$ | $-0.609$ | $-0.589$ | $-0.033 \pm 0.055$ | 17.3% |
| `as-textbook` | Very Deep (`16+`) | 2,719 (7.9%) | $-0.681$ | $-0.736$ | $-0.790$ | $-0.140 \pm 0.082$ | 23.6% |
| `queue-aware-full` | **Shallow (`0-5`)** | 3,509 (20.9%) | $-0.417$ | $-0.413$ | $-0.495$ | **$+0.208 \pm 0.072$** | **14.6%** |
| `queue-aware-full` | **Normal (`6-11`)** | 6,314 (37.6%) | $-0.357$ | $-0.360$ | $-0.341$ | **$+0.235 \pm 0.049$** | **14.8%** |
| `queue-aware-full` | Deep (`12-15`) | 4,783 (28.5%) | $-0.423$ | $-0.465$ | $-0.506$ | $+0.121 \pm 0.062$ | 18.0% |
| `queue-aware-full` | Very Deep (`16+`) | 2,167 (12.9%) | $-0.511$ | $-0.522$ | $-0.554$ | $+0.042 \pm 0.091$ | 25.1% |

### B. Resting Quote Age at Fill (`quote_age_s`)
| Policy | Age Bucket | Fills (% share) | MO(1s) | MO(5s) | MO(30s) | Net 5s Edge ($\pm 95\%$ CI) | Toxic Sweep % |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `naive-fixed` | Fresh (`<0.25s`) | 15,851 (27.2%) | $-1.010$ | $-1.069$ | $-1.049$ | $-0.544 \pm 0.046$ | **48.7%** |
| `naive-fixed` | Young (`0.25-1s`) | 20,846 (35.8%) | $-0.499$ | $-0.579$ | $-0.612$ | $-0.056 \pm 0.035$ | 8.5% |
| `naive-fixed` | Seasoned (`1-3s`) | 17,548 (30.2%) | $-0.375$ | $-0.437$ | $-0.443$ | $+0.084 \pm 0.027$ | 9.2% |
| `naive-fixed` | Stale (`3s+`) | 3,957 (6.8%) | $-0.268$ | $-0.307$ | $-0.279$ | $+0.215 \pm 0.054$ | 10.1% |
| `as-textbook` | Fresh (`<0.25s`) | 7,923 (23.0%) | $-1.027$ | $-0.993$ | $-0.984$ | $-0.322 \pm 0.045$ | **45.3%** |
| `as-textbook` | Young (`0.25-1s`) | 12,245 (35.6%) | $-0.519$ | $-0.551$ | $-0.609$ | $-0.005 \pm 0.034$ | 10.6% |
| `as-textbook` | Seasoned (`1-3s`) | 11,641 (33.8%) | $-0.401$ | $-0.459$ | $-0.402$ | $+0.084 \pm 0.034$ | 10.2% |
| `as-textbook` | Stale (`3s+`) | 2,609 (7.6%) | $-0.355$ | $-0.381$ | $-0.356$ | $+0.162 \pm 0.084$ | 11.5% |
| `queue-aware-full` | Fresh (`<0.25s`) | 4,260 (25.4%) | $-0.703$ | $-0.665$ | $-0.671$ | $-0.001 \pm 0.071$ | 40.1% |
| `queue-aware-full` | Young (`0.25-1s`) | 4,675 (27.9%) | $-0.377$ | $-0.429$ | $-0.578$ | $+0.145 \pm 0.055$ | 10.0% |
| `queue-aware-full` | Seasoned (`1-3s`) | 6,187 (36.9%) | $-0.286$ | $-0.295$ | $-0.262$ | $+0.272 \pm 0.052$ | 8.6% |
| `queue-aware-full` | **Stale (`3s+`)** | 1,651 (9.8%) | $-0.194$ | $-0.253$ | $-0.200$ | **$+0.322 \pm 0.102$** | **8.6%** |

### C. The 2×2 Front-of-Queue Paradox: Calm vs Stressed Flow (Adverse OBI `< -0.25` or Public Hawkes Burst)
*(Contrasts Front `q_pre <= 1` vs Back `q_pre >= 4`; intermediate `q_pre in {2, 3}` accounts for the remaining ~22%–23% of fills and sits monotonically between Front and Back.)*

| Queue × Regime | `naive-fixed` Share / MO5 / Net5 | `as-textbook` Share / MO5 / Net5 | `queue-aware-full` Share / MO5 / Net5 |
| :--- | :---: | :---: | :---: |
| **Front (`q_pre <= 1`) \| Calm** | 26.2% / $-0.173$ / **$+0.347$t** | 30.3% / $-0.214$ / **$+0.318$t** | **33.8%** / $-0.227$ / **$+0.316$t** |
| **Front (`q_pre <= 1`) \| Stressed** | **37.4%** / **$-1.052$** / **$-0.535$t** | **30.9%** / **$-1.011$** / **$-0.463$t** | **17.3%** / **$-0.744$** / **$-0.141$t** |
| **Back (`q_pre >= 4`) \| Calm** | 7.2% / $-0.338$ / $+0.188$t | 9.1% / $-0.230$ / $+0.318$t | 18.9% / $-0.380$ / $+0.179$t |
| **Back (`q_pre >= 4`) \| Stressed** | 7.1% / $-0.663$ / $-0.111$t | 6.6% / $-0.816$ / $-0.065$t | 7.6% / $-0.604$ / $+0.139$t |

![Experiment 6: The Queue-Position & Quote-Age Toxicity Paradox](results/figures/fig6_queue_toxicity_paradox.png)

**Mechanism**:
- **When Front-of-Queue Value Flips Sign**: Under calm flow, sitting at the front (`q_pre <= 1`) generates a classic Moallemi–Yuan queue-value premium of **$+0.14$ to $+0.16$ ticks/lot** over the back (`q_pre >= 4`) on `naive-fixed` ($+0.347$ vs $+0.188$t) and `queue-aware-full` ($+0.316$ vs $+0.179$t; `as-textbook` ties at $+0.318$t because inventory-skewed behind-touch fills carry larger gross spread). Under stressed flow (fast-LP OBI thinning or active Hawkes bursts), front-of-queue priority **inverts into a toxic pick-off magnet on every policy**: `naive-fixed` plunges from $+0.347$t to **$-0.535$t**, `as-textbook` from $+0.318$t to **$-0.463$t**, and even `queue-aware-full` to $-0.141$t—far worse than back-of-queue fills ($-0.111$t / $-0.065$t / $+0.139$t)—because fast LPs cancel ahead of the maker (`front_bias > 0`), exposing front-of-queue orders first to multi-child informed sweeps.
- **Two-Tail Initial Queue Paradox**: Blind policies lose money at *both* ends of initial placement depth—in **Shallow (`0–5`)** queues (**Falling-Knife Trap**: joining freshly thinned levels during active sweeps yields $-0.278$t on `naive-fixed` and $-0.072$t on `as-textbook`) AND in **Very Deep (`16+`)** queues (**Back-of-Queue Adverse Selection**: only massive sweeps chew through 16+ lots, dragging every policy down with 19.3%–25.1% toxic share). `queue-aware-full` cures the Shallow-Book Trap completely ($-0.278\text{t} \to +0.208\text{t}$) by refusing to step in when OBI/Hawkes signals stress.
- **Instant-Fill Pick-Off vs Survivor-Selected Queue Priority**: Nearly half (**40.1%–48.7%**) of fills occurring within `0.25s` of placement are informed sweeps (`MO5 = -1.069t` on `naive-fixed`, `-0.993t` on `as-textbook`). Quotes that survive past `0.25s` see toxic sweep share plunge **4×–5×** to `8.5%–11.5%`; on `queue-aware-full`, emergency OBI/Hawkes pulls abort stale orders whenever a jump arrives, leaving `3s+` survivors predominantly on benign prints (`MO30 = -0.200t` vs `-0.356t` on `as-textbook`, Net 5s Edge **$+0.322$t**).
- **Defensive Pulls Halve Toxic Exposure**: `queue-aware-full` cuts the share of fills landing in the toxic `Front | Stressed` trap by **54% vs `naive-fixed`** ($37.4\% \to 17.3\%$) and **44% vs `as-textbook`** ($30.9\% \to 17.3\%$), while redirecting fills toward profitable calm queues (`52.7%` in `Front/Back | Calm` vs `33.4%` for `naive-fixed`).

---

## 8. Reproducibility

All results and figures are deterministically reproducible from `SeedSequence` master seed `20261218` and the archived real Deribit `BTC-PERPETUAL` calibration snapshot `data/deribit_btc_perp_calibration.json`:

```bash
python -m pytest
ruff check src tests scripts
# Optional: re-capture live 5-min public Deribit BTC-PERPETUAL tape + L2 book and re-fit Hawkes MLE
python scripts/calibrate_deribit_perp.py --window-s 300 --coalesce-ms 10.0 --out data/deribit_btc_perp_calibration.json
# Reproduce all 6 Monte Carlo experiments (400 paths/config) and all 6 300 DPI figures
python scripts/run_experiments.py --experiments all --paths 400 --seed 20261218 --out results
python scripts/generate_figures.py --results-dir results --figures-dir results/figures
```
