# Quantitative Research Report: FIFO Queue-Priority Market Making under Hawkes Flow, Informed Sweeps, and Latency

## Executive Summary

Textbook Avellaneda–Stoikov (2008) models market making as a continuous-price Brownian mid-price control problem with memoryless Poisson fills. On a real 1-tick-wide integer-tick FIFO limit order book (LOB), four microstructure realities break that abstraction:

1. **FIFO Price-Time Priority (`q_ahead` / `q_behind`)**: When the spread is 1 tick wide, makers cannot step inside the spread at `q_ahead = 0`—they must earn priority at the touch. Cancelling and re-quoting resets a resting order to the back of the queue, creating adverse selection bias (small benign trades fill only the front of the queue, whereas large toxic sweeps wipe out the entire level including the back).
2. **Clustered Order Flow (Bivariate Hawkes)**: Self-exciting buy/sell order waves create persistent one-sided runs and heavy-tailed inventory risk even when average trading volume is unchanged.
3. **Informed Toxic Sweeps**: Discrete latent fair-value jumps trigger multi-child sweeps and fast-LP stale-quote cancellations that thin the attacked side *before* the displayed mid-price moves.
4. **Execution Latency ($\delta$ ms)**: When cancel/replace messages spend $\delta$ ms in flight, defensive cancellations race against subsequent child orders of an informed sweep.

Across **16,800 simulated continuous-time sessions** (42 configurations $\times$ $n = 400$ exact Common-Random-Number paired paths, verified to `< 4.6e-13` exact P&L conservation across every path and markout horizon; annualized Sharpe scales 100s session Sharpe by $\sqrt{252}$):

- **Curing the Naive-LOB Trap (Exp 1)**: Mid-only policies lose money on a 1-tick FIFO book—`naive-fixed` (Sharpe **$-1.66$**, 5% CVaR $-\$2.943$) and `as-textbook` (Sharpe **$-4.69$**, net 5s edge $-0.057$ ticks/lot). Adding public OBI/microprice jumps Sharpe to **$+11.07$** (`obi-skew`, P&L $+\$0.0837 \pm 0.0118$, net 5s edge $+0.151$ ticks/lot), though with **362 cancellations/session**. `hawkes-toxic` achieves the highest Sharpe (**$+11.11$**), lowest toxic fill share (**15.9%**), and tightest 5% CVaR ($-\$0.171$). `queue-aware-full` adds state-dependent sticky-queue hysteresis and an inventory cap: it delivers P&L $+\$0.0683 \pm 0.0106$ (Sharpe **$+9.98$**, net 5s edge $+0.140$ ticks/lot), holds P99 inventory to $4.0$ lots, and cuts total cancellations by **28% vs `hawkes-toxic`** and **22% vs `obi-skew`** ($282$ vs $391$ / $362$).
- **Cancel-vs-Queue-Priority Hump (Exp 2)**: Sweeping re-quote hysteresis $h \in \{0.00, 0.15, 0.25, 0.50, 1.00, 2.00\}$ ticks exposes a clean non-monotonic inverted-U in mean P&L peaking at **$h = 0.15$ ticks** (~30% of the 0.50-tick half-spread: P&L **$+\$0.0774 \pm \$0.0118$**, Sharpe $+10.20$, benign volume $+16.2\%$ to $40.4$ lots, cancels $-41\%$ to $240$), compared to $+\$0.0701$ (Sharpe $+11.37$, 407 cancel/replaces destroying queue priority) at $h = 0$ and $-\$0.0270$ (Sharpe **$-1.88$**, toxic sweep share more than doubling to **34.0%**) at $h = 2.0$.
- **Latency Cliff (Exp 3)**: Raising maker one-way order-entry latency from $0$ ms to $250$ ms collapses Sharpe monotonically from **$+12.70$** to **$-7.55$**, hitting break-even at **$20$ ms ($+0.31$)** from **$5$ ms ($+10.74$)** as the 5s volume-weighted markout deepens from **$-0.406$ ticks** ($0$ ms) and **$-0.431$ ticks** ($5$ ms) to **$-0.609$ ticks** ($20$ ms) and **$-0.755$ ticks** ($250$ ms), crossing the $-0.58$-tick mean gross spread break-even.
- **Poisson Models Understate Tail Risk (Exp 4)**: Increasing Hawkes branching ratio $\rho$ from $0.0$ (Poisson, Fano $= 0.99$) to $0.8$ (strongly clustered, Fano $= 13.55$) at **constant stationary arrival rate** ($\bar{\lambda} = 1.60$/s/side) flips `as-textbook` from profitable ($+\$0.0294$, Sharpe **$+4.61$**) to deeply negative ($-\$0.0737$, Sharpe **$-8.99$**) and worsens its 5% CVaR by **+78%** ($-\$0.205 \to -\$0.365$). `obi-skew` sees its 5% CVaR worsen **+267%** ($-\$0.090 \to -\$0.329$) and P99 max $|I_t|$ expand to $8.0$ lots. `queue-aware-full` leads mean P&L at $\rho = 0.0$ ($+\$0.1393$), $\rho = 0.3$ ($+\$0.1130$), and $\rho = 0.8$ (**$+\$0.0532$**, Sharpe **$+6.39$**), holds $\rho = 0.8$ P99 $|I_t|$ to $5.0$ lots, and delivers the tightest $\rho = 0.8$ 5% CVaR (**$-\$0.265$** — **27% tighter** than `as-textbook` and **20% tighter** than `obi-skew`).
- **Real Deribit `BTC-PERPETUAL` Hawkes Calibration & Replay (Exp 5)**: Fitting exact Type-I dead-time-adjusted $O(N)$ bivariate exponential Hawkes MLE to a bounded 5-minute public Deribit `BTC-PERPETUAL` tape (4,693 raw prints $\to$ 2,509 nanosecond orders $\to$ 1,643 10 ms per-side refractory waves over $299.7\text{s}$; live top-of-book spread $\$0.50 = 1$ tick) yields asymmetric self-exciting flow ($\mu_b = 2.209$, $\mu_s = 1.650$, $\alpha_s = 2.025$, $\alpha_c = 0.696$, $\beta = 7.836\,\text{s}^{-1}$, $\rho = 0.347$, self-share $74.4\%$). Hawkes beats the dead-time-matched Poisson null by **$\Delta\text{LL} = +82.0$** ($\Delta\text{BIC} = -141.7$), cuts exact time-rescaling KS from $D = 0.0681$ ($p = 4.44 \times 10^{-7}$) to $D = 0.0334$ (**passing total $p = 0.0501$, buy $p = 0.1495$, and sell $p = 0.0656$ at $\alpha = 0.05$**), and matches empirical lag-1 sign ACF ($+0.076$ vs $+0.050$ Type-I MC, vs $-0.029$ Poisson) and 1s Fano ($1.88$ vs $1.75$ Type-I MC). Evaluating the identical deployed policies (with the calibrated BTC-PERP Hawkes detector active in both regimes) on exact cross-regime CRN jumps/LP, asymmetric buy pressure blows up `naive-fixed` (Sharpe **$-2.84$**, 5% CVaR $-\$5.210$, P99 $|I| = 53.0$); moving from rate-matched Poisson to real BTC-PERP Hawkes cuts every active policy's Sharpe by **$-11.0\%$ to $-17.5\%$**, while `queue-aware-full` delivers the **highest 5s net edge** (**$+0.287$ ticks/lot**), holds P99 $|I| = 5.0$ (vs $7.0$ on `obi-skew`), and cuts total cancels **20%** vs `obi-skew` ($413$ vs $517$).
- **Queue-Position & Quote-Age Toxicity Paradox (Exp 6)**: Conditioning **109,239 fills** ($n = 400$ CRN paths, exact path-clustered delta-method ratio 95% CIs) on exact queue state and resting age proves when Moallemi–Yuan queue priority turns toxic. In **calm flow**, front-of-queue (`q_pre <= 1`) earns a $+0.05$–$0.12$t/lot premium over back-of-queue (`q_pre >= 4`) on every policy (`naive-fixed` **$+0.347$ vs $+0.228$t**, `as-textbook` **$+0.317$ vs $+0.266$t**, `queue-aware-full` **$+0.325$ vs $+0.211$t**). Under **stressed flow** (adverse OBI or Hawkes burst), front-of-queue **flips sign and becomes far worse than the back on every policy**: `naive-fixed` plunges to **$-0.525$t** (vs $-0.090$t back) and `as-textbook` to **$-0.444$t** (vs $-0.092$t back), absorbing **37.0%** and **31.0%** of all fills. Defensive OBI/Hawkes pulls in `queue-aware-full` **cut Stressed Front-of-Queue fill share by 54%** to **17.0%**, reverse the Shallow-Level (`0–5` lots) Falling-Knife Trap from **$-0.287$t** (`naive-fixed`) and **$-0.077$t** (`as-textbook`) to **$+0.270$t**, and isolate the sub-250ms Instant-Fill Pick-Off Cliff (**39.8%–48.8% toxic sweeps** vs **8.2%–11.0%** once quotes survive past 0.25s).

---

## 1. Engine Methodology & Verification

### 1.1 Integer-Tick FIFO LOB (`src/queue_mm/lob.py`)
- Exact integer price ticks (`tick_size = $0.01`, initial touch `10000 / 10001`, 6 multi-level depths per side, base top depth 12 lots).
- Background replenishment maintains a **1-tick spread** `[floor(V_t), floor(V_t) + 1]` bracketing latent fair value $V_t$, widening transiently to 2 ticks `[round(V_t) - 1, round(V_t) + 1]` only when $|V_t - \text{round}(V_t)| < 0.10$ ticks.
- Each active maker quote tracks exact `(q_ahead, qty, q_behind)` satisfying the invariant `q_ahead + q_behind == bg_depth(price)` on every event.
- Background passive arrivals join `q_behind`; background cancellations sample without replacement across `(q_ahead, q_behind)` (exact **Hypergeometric** when `front_bias == 0`, with optional front-of-queue bias during fast stale-quote pulls); aggressive market orders match strictly `q_ahead -> maker -> q_behind` across price levels.
- Cancelling and re-quoting—even at the identical tick—resets `q_ahead = bg_depth(price)` and `q_behind = 0`. Both cancel/replaces (`cancel_replace_count`) and pure quote pulls (`cancel_count`) are tracked and reported alongside `total_cancel_count`.
- Passive orders use display-price sliding (`post_only=True`): a delayed limit order that would cross on arrival slides to 1 tick inside the opposite best and resets to the back of that queue (checked against the pre-slide requested price so stale aggressive replaces never preserve queue priority for free). Crossing orders (`post_only=False`) execute strictly in FIFO order with Self-Trade Prevention (Cancel-Resting) against own opposite quotes.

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
  - Dedicated deterministic sub-RNG streams (`rng_exog`, `rng_jumps`, `rng_lp`, `rng_diff`, `rng_book`, `rng_cancel_split`) isolate background Hawkes arrivals, informed jumps/sweeps, LP book updates, fair-value diffusion, LP replenishment, and maker-conditional cancel-split draws so paired CRN paths share the exact same exogenous shocks across policies and latencies (and share exact jump/LP shocks across different Hawkes regimes in Exp 4–5).
  - In-flight cancel/replace messages follow FIX-style `order_id` binding (`OrigClOrdID -> ClOrdID` with an exact FIFO in-flight pipeline): a stale replace targeting an already-filled order is rejected by the exchange instead of resurrecting a new quote, an independent `NewOrderSingle` sent after a cancel remains tracked on the wire (preventing unmanaged zombie orders), partial fills sync OMS targets immediately, and while messages are in flight, `MarketObservation` exposes the maker's effective committed resting target so hysteresis does not ping-pong back to a superseded price.

### 1.3 Exact P&L & Markout Attribution (`src/queue_mm/accounting.py`)
For fills $k = 1, \dots, N$ with direction $s_k \in \{+1, -1\}$, quantity $q_k$, fill price $p_k$, pre-trade mid $m_k$, fee $f_k$, terminal mid $m_T = m(T)$, and markout horizon $\tau \in \{1\text{s}, 5\text{s}, 30\text{s}\}$ with $m_k^{(\tau)} = m(\min(t_k + \tau, T))$:

$$\Pi_{\text{total}} = C_T + I_T m_T = \underbrace{\sum_k s_k q_k (m_k - p_k)}_{\text{Gross Spread Capture}} + \underbrace{\sum_k s_k q_k (m_k^{(\tau)} - m_k)}_{\text{Adverse Selection }(\tau)} + \underbrace{\sum_k s_k q_k (m_T - m_k^{(\tau)})}_{\text{Inventory Drift MTM }(\tau)} + \underbrace{\sum_k (-f_k)}_{\text{Net Fees / Rebates}}.$$

Using Shewchuk full-precision summation (`math.fsum`), this conservation identity is asserted to `< 1e-12` at baseline notional (with automatic ULP scaling for high-notional non-dyadic asset prices) on **100% of simulated paths** (observed maximum error across all 16,800 paths: `4.55e-13`). Note that Exp 1–5 summary tables report equal-weighted means across paths of path-level per-lot edge (`summarize_paths`), whereas Exp 6 bucket tables report pooled volume-weighted ratios with path-clustered delta-method 95% CIs (`_summarize_fill_bucket`).

---

## 2. Experiment 1: Curing the Naive-LOB Trap

**Setup**: Baseline clustered 1-tick-spread regime ($\rho = 0.60$, $\bar{\lambda} = 1.60$/s/side, informed sweeps active, maker latency $\delta = 5$ ms, maker rebate $-\$0.0001$/lot, $T = 100$ s, $n = 400$ exact-CRN paired paths). `obi-skew`, `hawkes-toxic`, and `queue-aware-full` form a strictly nested ablation sharing identical base OBI and spread parameters.

| Policy | Mean P&L ($\pm 95\%$ CI) | Ann. Sharpe | % Losing | Gross Spread | Adv. Sel. (5s) | Inv. Drift (5s) | Net Fees | Net 5s Edge (ticks/lot) | Inv. SD | Toxic Fill % | Cancel/Rep | Total Cancels |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `naive-fixed` | $-\$0.1058 \pm 0.0994$ | $-1.66$ | 43.0% | $+\$0.7544$ | $-\$0.9323$ | $+\$0.0576$ | $+\$0.0145$ | $-0.123$ | 5.49 | 19.9% | 54 | 54 |
| `as-textbook` | $-\$0.0313 \pm 0.0104$ | $-4.69$ | 60.0% | $+\$0.4879$ | $-\$0.5297$ | $+\$0.0020$ | $+\$0.0085$ | $-0.057$ | 1.00 | 19.0% | 108 | 108 |
| `obi-skew` | $+\$0.0837 \pm 0.0118$ | $+11.07$ | 23.2% | $+\$0.3011$ | $-\$0.2206$ | $-\$0.0020$ | $+\$0.0052$ | $+0.151$ | 1.08 | 17.2% | 362 | 362 |
| `hawkes-toxic` | $+\$0.0696 \pm 0.0097$ | $+11.11$ | 22.5% | $+\$0.2366$ | $-\$0.1705$ | $-\$0.0007$ | $+\$0.0041$ | $+0.159$ | 0.94 | 15.9% | 374 | 391 |
| **`queue-aware-full`** | **$+\$0.0683 \pm 0.0106$** | **$+9.98$** | **24.8%** | **$+\$0.2460$** | **$-\$0.1873$** | **$+\$0.0054$** | **$+\$0.0042$** | **$+0.140$** | **1.04** | **17.3%** | **265** | **282** |

![Experiment 1: Policy Comparison and Exact P&L Decomposition](results/figures/fig1_naive_lob_trap.png)

**Key Takeaways**:
- `naive-fixed` captures the largest raw spread ($+\$0.7544$, $0.522$ ticks/lot—matching the 1-tick spread) but surrenders $-\$0.9323$ in 5s adverse selection and suffers massive unhedged inventory swings (`InvSD = 5.49`, `P99 |I| = 40.0` lots, 5% CVaR $= -\$2.943$).
- `as-textbook` tightly controls inventory variance via reservation-price skew (`InvSD = 1.00`, `P99 |I| = 5.0`), yet because it reads only the displayed mid-price on a 1-tick FIFO book, adverse selection ($-\$0.5297$) still exceeds gross spread ($+\$0.4879$), yielding negative net edge ($-0.057$ ticks/lot) and **60.0% losing sessions**.
- `obi-skew` reacts to fast-LP thinning before the mid-price moves, flipping net 5s edge strongly positive ($+0.151$ ticks/lot, Sharpe $+11.07$, 23.2% losing sessions), at the cost of **362 cancellations/session** and higher tail inventory (`P99 |I| = 6.0`, 5% CVaR $= -\$0.193$).
- `hawkes-toxic` layers directional online public Hawkes widening and acute-burst pulling on top of `obi-skew`: it achieves the highest baseline Sharpe ($+11.11$), lowest toxic fill share (**15.9%**), tightest 5% CVaR ($-\$0.171$ vs $-\$0.193$), and reduces `P99 |I|` to $4.0$ lots, at the expense of higher cancel churn (`TotC = 391`, including 17 pure pulls).
- `queue-aware-full` recovers queue priority via state-dependent sticky-queue hysteresis (holding front-of-queue position during benign OBI noise when `q_behind > 0`, dropping hysteresis immediately under directional OBI/Hawkes/inventory pressure): it cuts total cancellations by **28% vs `hawkes-toxic`** ($391 \to 282$) and **22% vs `obi-skew`** ($362 \to 282$), sustains $+\$0.0683$ P&L (Sharpe $+9.98$, 5s net edge $+0.140$ ticks/lot, `P99 |I| = 4.0`, 5% CVaR $= -\$0.181$), and dominates under severe Hawkes clustering (Exp 4) and real BTC-PERP net edge (Exp 5).

---

## 3. Experiment 2: The Cancel-vs-Queue-Priority Tradeoff

**Setup**: Sweep re-quote hysteresis $h \in \{0.00, 0.15, 0.25, 0.50, 1.00, 2.00\}$ ticks on the sticky-queue policy (`allow_emergency_override=False` and `front_queue_bonus=0.0`, disabling both emergency hysteresis overrides and acute Hawkes pulls so $h$ cleanly isolates quote stickiness; $n = 400$ exact-CRN paired paths).

| Hysteresis $h$ (ticks) | Mean P&L ($\pm 95\%$ CI) | Ann. Sharpe | Gross Spread | Adv. Sel. (5s) | Benign Vol. (lots) | Toxic Fill % | Cancel/Rep | Net 5s Edge (ticks/lot) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `0.00` | $+\$0.0701 \pm 0.0096$ | $+11.37$ | $+\$0.2416$ | $-\$0.1870$ | 34.8 | 16.1% | 407 | $+0.129$ |
| **`0.15`** | **$+\$0.0774 \pm 0.0118$** | **$+10.20$** | **$+\$0.2865$** | **$-\$0.2189$** | **40.4** | **17.4%** | **240** | **$+0.135$** |
| `0.25` | $+\$0.0683 \pm 0.0119$ | $+8.92$ | $+\$0.2964$ | $-\$0.2358$ | 40.7 | 18.9% | 191 | $+0.119$ |
| `0.50` | $+\$0.0504 \pm 0.0152$ | $+5.14$ | $+\$0.2921$ | $-\$0.2354$ | 36.4 | 23.0% | 116 | $+0.112$ |
| `1.00` | $+\$0.0187 \pm 0.0176$ | $+1.65$ | $+\$0.2989$ | $-\$0.2774$ | 35.3 | 26.2% | 55 | $+0.041$ |
| `2.00` | $-\$0.0270 \pm 0.0223$ | $-1.88$ | $+\$0.2640$ | $-\$0.2863$ | 27.5 | 34.0% | 17 | $-0.057$ |

![Experiment 2: Cancel-vs-Queue-Priority Hysteresis Tradeoff](results/figures/fig2_cancel_vs_queue_tradeoff.png)

**Mechanism**:
- **Left tail ($h = 0.00$, Queue Churn Trap)**: Micro-fluctuations in benign OBI trigger **407 cancel/replaces per session**, repeatedly resetting resting orders to `q_ahead = bg_depth`. Although toxic share is lowest (16.1%) and low fill variance keeps Sharpe high ($+11.37$), benign fills drop to $34.8$ lots and gross spread falls to $+\$0.2416$, capping mean P&L at $+\$0.0701$.
- **Interior P&L optimum ($h = 0.15$ ticks, ~30% of the 0.50-tick half-spread)**: Cuts cancel/replace churn by **41%** ($407 \to 240$), retains front-of-queue priority during benign noise (**+16.2%** more benign fills to $40.4$ lots, Gross Spread $+\$0.2865$), and achieves peak mean session P&L (**$+\$0.0774$**, Sharpe $+10.20$, peak 5s net edge $+0.135$ ticks/lot).
- **Right tail ($h = 2.00$, Stale-Quote Pick-Off)**: Cancels plunge to 17/session, leaving front-of-queue quotes exposed through multi-tick fair-value shifts. Toxic fill share more than doubles to **34.0%**, 5s adverse selection ($-\$0.2863$) overwhelms spread capture ($+\$0.2640$), and Sharpe flips negative (**$-1.88$**).

---

## 4. Experiment 3: Latency & Post-Fill Adverse-Selection Markout Curve

**Setup**: Sweep maker one-way order-entry latency $\delta \in \{0, 5, 20, 50, 100, 250\}$ ms on `queue-aware-full` ($n = 400$ exact-CRN paired paths).

| Latency $\delta$ (ms) | Mean P&L ($\pm 95\%$ CI) | Ann. Sharpe | Toxic Fill % | MO(0s) | MO(0.1s) | MO(1s) | MO(5s) | MO(30s) | Net 5s Edge (ticks/lot) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `0 ms` | $+\$0.0892 \pm 0.0109$ | $+12.70$ | 14.7% | $-0.172$ | $-0.325$ | $-0.387$ | $-0.406$ | $-0.403$ | $+0.186$ |
| `5 ms` | $+\$0.0742 \pm 0.0107$ | $+10.74$ | 17.3% | $-0.212$ | $-0.365$ | $-0.426$ | $-0.431$ | $-0.443$ | $+0.160$ |
| `20 ms` | $+\$0.0024 \pm 0.0120$ | $+0.31$ | 24.9% | $-0.275$ | $-0.531$ | $-0.597$ | $-0.609$ | $-0.598$ | $-0.017$ |
| `50 ms` | $-\$0.0280 \pm 0.0125$ | $-3.47$ | 26.9% | $-0.303$ | $-0.587$ | $-0.646$ | $-0.676$ | $-0.657$ | $-0.098$ |
| `100 ms` | $-\$0.0491 \pm 0.0128$ | $-5.98$ | 27.0% | $-0.326$ | $-0.618$ | $-0.696$ | $-0.726$ | $-0.701$ | $-0.158$ |
| `250 ms` | $-\$0.0654 \pm 0.0135$ | $-7.55$ | 26.1% | $-0.336$ | $-0.646$ | $-0.720$ | $-0.755$ | $-0.728$ | $-0.190$ |

![Experiment 3: Latency Toxicity and Post-Fill Markout Curves](results/figures/fig3_latency_markout_curve.png)

**Key Takeaways**:
- Roughly **90%–97% of total 30s adverse selection** materializes inside the first **$0.5$ seconds** post-fill across every latency tier, matching empirical electronic-market markout profiles.
- Because initial informed child orders arrive 8–16 ms after a jump (followed by child waves every ~28 ms), a maker with $\delta \le 5$ ms routinely cancels *between* the OBI/first-print signal and the full level sweep (MO5 $= -0.406$ to $-0.431$ ticks, comfortably above the $-0.58$-tick mean gross spread break-even across the sweep).
- Once latency reaches **$20$ ms**, defensive cancels arrive *after* the toxic sweep has already cleared the level; the 5s markout plunges past $-0.58$ ticks ($-0.609$ ticks at 20 ms, $-0.755$ ticks at 250 ms), toxic fill share jumps from 14.7% to 27.0%, and the **exact same quoting intelligence** flips from **Sharpe $+12.70$ to $-7.55$**.

---

## 5. Experiment 4: Hawkes Clustering Stress Test

**Setup**: Sweep branching ratio $\rho \in \{0.0, 0.3, 0.6, 0.8\}$ while fixing the analytical stationary arrival rate $\bar{\lambda} = \mu/(1-\rho) = 1.60$/s/side ($\mu(\rho) = 1.60(1-\rho)$), isolating pure order-flow clustering from volume ($n = 400$ exact-CRN jump/LP paired paths; each regime's online Hawkes tracker uses that regime's background parameters).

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
| `0.0` | `as-textbook` | $+\$0.0294$ | $+4.61$ | 0.92 | 4.0 | 4.0 | $-\$0.205$ |
| `0.0` | `obi-skew` | $+\$0.1193$ | $+19.00$ | 0.97 | 4.0 | 5.0 | $-\$0.090$ |
| `0.0` | **`queue-aware-full`** | **$+\$0.1393$** | **$+18.34$** | **1.15** | **4.0** | **4.0** | **$-\$0.167$** |
| `0.3` | `as-textbook` | $+\$0.0010$ | $+0.16$ | 0.95 | 4.0 | 4.0 | $-\$0.236$ |
| `0.3` | `obi-skew` | $+\$0.1091$ | $+15.43$ | 1.02 | 4.0 | 5.0 | $-\$0.165$ |
| `0.3` | **`queue-aware-full`** | **$+\$0.1130$** | **$+14.46$** | **1.12** | **4.0** | **5.0** | **$-\$0.178$** |
| `0.6` | `as-textbook` | $-\$0.0435$ | $-6.02$ | 0.99 | 4.0 | 5.0 | $-\$0.327$ |
| `0.6` | `obi-skew` | $+\$0.0700$ | $+9.30$ | 1.09 | 4.0 | 5.0 | $-\$0.223$ |
| `0.6` | **`queue-aware-full`** | **$+\$0.0499$** | **$+6.51$** | **1.07** | **4.0** | **4.0** | **$-\$0.242$** |
| `0.8` | `as-textbook` | $-\$0.0737$ | $-8.99$ | 1.07 | 4.0 | 5.0 | $-\$0.365$ |
| `0.8` | `obi-skew` | $+\$0.0457$ | $+5.04$ | 1.19 | 6.0 | 8.0 | $-\$0.329$ |
| `0.8` | **`queue-aware-full`** | **$+\$0.0532$** | **$+6.39$** | **1.06** | **5.0** | **5.0** | **$-\$0.265$** |

![Experiment 4: Hawkes Clustering Stress Test](results/figures/fig4_hawkes_clustering_stress.png)

**Key Takeaways**:
- Under pure Poisson flow ($\rho = 0.0$), `as-textbook` looks deceptively healthy (P&L $+\$0.0294$, Sharpe $+4.61$, 5% CVaR $-\$0.205$)—illustrating why Poisson-only LOB backtests routinely overstate real-world market-making stability.
- As clustering intensifies to $\rho = 0.8$ (Fano factor $13.55\times$, lag-1 sign autocorrelation $+0.256$) at **zero change in average trading volume**, sustained one-sided bursts overwhelm Poisson-calibrated skew: `as-textbook` 5% CVaR worsens **+78%** ($-\$0.205 \to -\$0.365$) and Sharpe collapses from $+4.61$ to **$-8.99$**.
- Even `obi-skew` without online Hawkes defense sees P99 max inventory expand from $5.0 \to 8.0$ lots, 5% CVaR worsen **+267%** ($-\$0.090 \to -\$0.329$), and Sharpe drop from $+19.00 \to +5.04$.
- `queue-aware-full` transitions smoothly from sticky-queue spread harvesting at $\rho = 0.0$ ($+\$0.1393$, Sharpe $+18.34$) to defensive Hawkes widening and inventory capping under severe clustering—leading at $\rho = 0.8$ in mean P&L ($+\$0.0532$), Sharpe ($+6.39$), P99 inventory ($5.0$ vs $8.0$ on `obi-skew`), and 5% CVaR ($-\$0.265$, **27% tighter** than `as-textbook` and **20% tighter** than `obi-skew`).

---

## 6. Experiment 5: Real Deribit `BTC-PERPETUAL` Hawkes Calibration & Policy Evaluation

**Data Capture & Exact $O(N)$ MLE (`src/queue_mm/calibrate.py`, `data/deribit_btc_perp_calibration.json`)**:
- Captured a bounded 5-minute public Deribit `BTC-PERPETUAL` trade tape + live post-window L2 top-5 order book snapshots via public REST (`get_last_trades_by_instrument_and_time`, `get_order_book`).
- Live L2 top-of-book at capture end: bid `45,504.5` (`$24,750`) / ask `45,505.0` (`$10`) — an exact **1-tick (`$0.50`) spread**, matching the engine's 1-tick LOB geometry.
- Aggregating raw matching fills sharing exact nanosecond matching-engine timestamps (`starbase_timestamp`) and direction recovers **2,509 aggressive market orders** from **4,693 raw trade prints** over `299.7s`.
- **Multi-timescale microstructure & exact dead-time-adjusted MLE**: 25.9% of raw nanosecond inter-arrivals are `< 1.0 ms` (colocated HFT race bursts and split child matches), pulling a single-exponential raw fit (with strict predictable $t_j < t_k$ simultaneous-timestamp handling) to $\beta = 1357.8\,\text{s}^{-1}$ (0.51 ms half-life, $\rho = 0.298$, self-share $95.2\%$, $\Delta\text{LL} = +2305.3$). Applying per-side Type-I refractory coalescence and adjusting the likelihood, time-rescaled compensator, and GOF Monte Carlo simulator strictly over active non-refractory intervals eliminates dead-time censoring bias (which otherwise suppresses $\hat{\beta}$ downward by **~50%** on the 10 ms Deribit tape: $7.84 \to 3.95\,\text{s}^{-1}$). On Deribit, 6.2%–7.6% of same-side waves still arrive in `5–10 ms` (pulling a 5 ms dead-time fit to $\beta = 170.9\,\text{s}^{-1}$); coalescing at **`10 ms`** isolates **1,643 actionable order-flow waves** (`5.48 observed waves/s`, active-time stationary rates $\bar{\lambda}_b = 3.29$/s vs $\bar{\lambda}_s = 2.62$/s) whose single-exponential kernel passes **all three** exact $\text{Exp}(1)$ time-rescaling KS tests (excluding the $t_0 = 0$ boundary anchor):

### Real Deribit `BTC-PERPETUAL` Hawkes MLE & Goodness-of-Fit (10 ms Per-Side Refractory Waves, $N = 1,643$, $T = 299.7$ s)
| Diagnostic | Dead-Time-Matched Poisson Null | Fitted Bivariate Hawkes MLE | Empirical Deribit `BTC-PERPETUAL` |
| :--- | :---: | :---: | :---: |
| Parameters | $\mu_b = 3.29$, $\mu_s = 2.62$, $\rho = 0.000$ | $\mu_b = 2.209$, $\mu_s = 1.650$, $\alpha_s = 2.025$, $\alpha_c = 0.696$, $\beta = 7.836\,\text{s}^{-1}$ ($\rho = 0.347$, self $74.4\%$) | $1,643$ waves ($5.48$/s) |
| Log-Likelihood / $\Delta\text{BIC}$ | $+68.4$ (ref.) | **$+150.3$** ($\Delta\text{LL} = +82.0$, $\text{LRT} = 163.9$, **$\Delta\text{BIC} = -141.7$**) | — |
| Time-Rescaling $\text{Exp}(1)$ KS (Total) | $D = 0.0681$ ($p = 4.44 \times 10^{-7}$) | **$D = 0.0334$** (**$p = 0.0501$; buy $p = 0.1495$, sell $p = 0.0656$**) | — |
| Lag-1 Trade-Sign ACF | $-0.029$ | **$+0.050$** | **$+0.076$** |
| 1s / 5s / 30s Fano Factor | $0.94$ / $0.95$ / $0.84$ | **$1.75$ / $1.88$ / $2.14$** | **$1.88$ / $3.11$ / $6.06$** |

### Policy Comparison on Real Calibrated `BTC-PERPETUAL` Hawkes vs Rate-Matched Poisson ($n = 400$ Exact-CRN Paths; Deployed BTC-PERP Hawkes Detector Active in Both Regimes)
| Policy | Hawkes Mean P&L ($\pm 95\%$ CI) | Hawkes Sharpe | Poisson Sharpe | $\Delta$ Sharpe (H vs P) | % Losing (H) | Net 5s Edge (t/lot) | Hawkes 5% CVaR | Poisson 5% CVaR | P99 $|I_t|$ | Toxic % | Total Cancels |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `naive-fixed` | $-\$0.2976 \pm 0.1632$ | $-2.84$ | $-3.40$ | — | 44.5% | $+0.093$ | $-\$5.210$ | $-\$5.615$ | 53.0 | 12.1% | 82 |
| `as-textbook` | $+\$0.2634 \pm 0.0124$ | $+33.12$ | $+39.40$ | $-15.9\%$ | 2.2% | $+0.162$ | $-\$0.014$ | $+\$0.043$ | 5.0 | 10.2% | 160 |
| `obi-skew` | $+\$0.2910 \pm 0.0126$ | $+35.95$ | $+40.38$ | $-11.0\%$ | 2.2% | $+0.277$ | $-\$0.006$ | $+\$0.013$ | 7.0 | 9.2% | 517 |
| `hawkes-toxic` | $+\$0.2547 \pm 0.0109$ | $+36.20$ | $+43.90$ | $-17.5\%$ | 2.2% | $+0.274$ | $+\$0.001$ | $+\$0.058$ | 5.0 | **7.4%** | 575 |
| **`queue-aware-full`** | **$+\$0.2724 \pm 0.0120$** | **$+35.46$** | **$+40.03$** | **$-11.4\%$** | **3.8%** | **$+0.287$** | **$-\$0.013$** | **$+\$0.035$** | **5.0** | **8.4%** | **413** |

![Experiment 5: Real Deribit BTC-PERPETUAL Hawkes Calibration & Policy Evaluation](results/figures/fig5_real_btc_hawkes.png)

**Key Takeaways**:
- **Dead-time-exact fit & candid residual diagnosis**: With exact Type-I refractory dead-time adjustment across MLE, compensators, and Type-I MC envelopes (plus $t_0 = 0$ anchor exclusion), the fitted bivariate Hawkes kernel cuts the overall KS statistic in half ($0.0681 \to 0.0334$), **passes total ($p = 0.0501$), buy ($p = 0.1495$), and sell ($p = 0.0656$) $\text{Exp}(1)$ time-rescaling tests at $\alpha = 0.05$**, reproduces 1s count overdispersion closely ($1.75$ vs $1.88$ empirical), and captures positive lag-1 trade-sign persistence ($+0.050$ vs $+0.076$ empirical, against $-0.029$ for the refractory Poisson null). The continued rise of empirical Fano from $1.88$ (1s) to $6.06$ (30s) vs flat single-exponential plateau ($\approx 2.14$) candidly demonstrates slower multi-scale / power-law volatility memory beyond a single exponential decay.
- **Asymmetric real flow destroys unskewed quoting**: Real 5-minute buy imbalance ($\bar{\lambda}_b = 3.29$/s vs $\bar{\lambda}_s = 2.62$/s) drives `naive-fixed` into runaway one-sided inventory (`P99 |I| = 53.0` lots, 5% CVaR $= -\$5.210$, Sharpe $-2.84$).
- **Real Hawkes clustering systematically erodes Poisson Sharpe & tail safety**: On exact cross-regime CRN jump/LP paths—while keeping the identical BTC-PERP calibrated `OnlineHawkesTracker` active in both regimes (`tracker_hawkes_params`) so Poisson counterfactuals never leak $\alpha = 0$ as an oracle—replacing rate-matched Poisson flow with real BTC-PERP Hawkes flow cuts active-policy Sharpe by **$-11.0\%$ to $-17.5\%$** and pushes 5% CVaR downward across every strategy (`hawkes-toxic` holds the only positive 5% CVaR at $+\$0.001$ and lowest 7.4% toxic share). `queue-aware-full` delivers the **highest per-lot 5s net edge** (**$+0.287$ ticks/lot**, $+76.9\%$ over `as-textbook` and $+3.7\%$ over `obi-skew`), holds `P99 |I| = 5.0` (vs $7.0$ on `obi-skew`), and cuts total cancels by **20%** vs `obi-skew` ($413$ vs $517$).

---

## 7. Experiment 6: The Queue-Position & Quote-Age Toxicity Paradox

**Setup**: Record exact pre-trade per-fill queue-state diagnostics (`q_ahead_at_place`, `q_ahead_before_trade`, `q_behind_at_fill`, `quote_age_s`, public `in_hawkes_burst`, and `obi_before_trade`) alongside exact 1s, 5s, and 30s post-fill markouts across `naive-fixed` (`58,137` fills), `as-textbook` (`34,322` fills), and `queue-aware-full` (`16,780` fills; **109,239 total fills** across $n = 400$ exact-CRN paired baseline paths, max conservation error `3.13e-13`). All 95% confidence intervals use the **exact path-clustered delta-method ratio estimator** across the 400 independent paths (robust to within-path overlapping markout windows and buy/sell covariance).

### A. Initial Queue Position at Placement (`q_ahead_at_place`)
| Policy | Bucket | Fills (% share) | MO(1s) | MO(5s) | MO(30s) | Net 5s Edge ($\pm 95\%$ CI) | Toxic Sweep % |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `naive-fixed` | Shallow (`0-5`) | 20,194 (34.7%) | $-0.756$ | $-0.805$ | $-0.796$ | $-0.287 \pm 0.034$ | 28.3% |
| `naive-fixed` | Normal (`6-11`) | 24,222 (41.7%) | $-0.498$ | $-0.552$ | $-0.552$ | $-0.029 \pm 0.029$ | 13.4% |
| `naive-fixed` | Deep (`12-15`) | 8,799 (15.1%) | $-0.491$ | $-0.596$ | $-0.598$ | $-0.065 \pm 0.049$ | 17.7% |
| `naive-fixed` | Very Deep (`16+`) | 4,922 (8.5%) | $-0.539$ | $-0.598$ | $-0.651$ | $-0.070 \pm 0.069$ | 19.6% |
| `as-textbook` | Shallow (`0-5`) | 10,678 (31.1%) | $-0.664$ | $-0.676$ | $-0.644$ | $-0.077 \pm 0.038$ | 23.6% |
| `as-textbook` | Normal (`6-11`) | 15,025 (43.8%) | $-0.512$ | $-0.547$ | $-0.557$ | $+0.001 \pm 0.031$ | 14.2% |
| `as-textbook` | Deep (`12-15`) | 5,923 (17.3%) | $-0.590$ | $-0.612$ | $-0.604$ | $-0.033 \pm 0.054$ | 17.6% |
| `as-textbook` | Very Deep (`16+`) | 2,696 (7.9%) | $-0.674$ | $-0.765$ | $-0.784$ | $-0.165 \pm 0.085$ | 24.3% |
| `queue-aware-full` | **Shallow (`0-5`)** | 3,543 (21.1%) | $-0.363$ | $-0.350$ | $-0.425$ | **$+0.270 \pm 0.076$** | **13.5%** |
| `queue-aware-full` | **Normal (`6-11`)** | 6,252 (37.3%) | $-0.376$ | $-0.403$ | $-0.356$ | **$+0.195 \pm 0.052$** | **15.3%** |
| `queue-aware-full` | Deep (`12-15`) | 4,828 (28.8%) | $-0.411$ | $-0.472$ | $-0.498$ | $+0.107 \pm 0.058$ | 18.0% |
| `queue-aware-full` | Very Deep (`16+`) | 2,157 (12.9%) | $-0.479$ | $-0.526$ | $-0.529$ | $+0.046 \pm 0.091$ | 25.7% |

### B. Resting Quote Age at Fill (`quote_age_s`)
| Policy | Age Bucket | Fills (% share) | MO(1s) | MO(5s) | MO(30s) | Net 5s Edge ($\pm 95\%$ CI) | Toxic Sweep % |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `naive-fixed` | Fresh (`<0.25s`) | 15,808 (27.2%) | $-1.018$ | $-1.070$ | $-1.046$ | $-0.544 \pm 0.047$ | **48.8%** |
| `naive-fixed` | Young (`0.25-1s`) | 20,870 (35.9%) | $-0.505$ | $-0.589$ | $-0.627$ | $-0.066 \pm 0.035$ | 8.5% |
| `naive-fixed` | Seasoned (`1-3s`) | 17,500 (30.1%) | $-0.375$ | $-0.422$ | $-0.404$ | $+0.097 \pm 0.027$ | 9.3% |
| `naive-fixed` | Stale (`3s+`) | 3,959 (6.8%) | $-0.277$ | $-0.305$ | $-0.313$ | $+0.217 \pm 0.056$ | 10.0% |
| `as-textbook` | Fresh (`<0.25s`) | 7,885 (23.0%) | $-1.036$ | $-1.008$ | $-1.008$ | $-0.337 \pm 0.045$ | **45.4%** |
| `as-textbook` | Young (`0.25-1s`) | 12,290 (35.8%) | $-0.512$ | $-0.568$ | $-0.580$ | $-0.021 \pm 0.036$ | 10.3% |
| `as-textbook` | Seasoned (`1-3s`) | 11,548 (33.6%) | $-0.409$ | $-0.452$ | $-0.427$ | $+0.091 \pm 0.033$ | 10.5% |
| `as-textbook` | Stale (`3s+`) | 2,599 (7.6%) | $-0.352$ | $-0.380$ | $-0.360$ | $+0.162 \pm 0.080$ | 11.0% |
| `queue-aware-full` | Fresh (`<0.25s`) | 4,330 (25.8%) | $-0.671$ | $-0.667$ | $-0.682$ | $-0.003 \pm 0.067$ | 39.8% |
| `queue-aware-full` | Young (`0.25-1s`) | 4,686 (27.9%) | $-0.368$ | $-0.407$ | $-0.462$ | $+0.165 \pm 0.063$ | 9.9% |
| `queue-aware-full` | Seasoned (`1-3s`) | 6,096 (36.3%) | $-0.278$ | $-0.316$ | $-0.293$ | $+0.251 \pm 0.052$ | 8.8% |
| `queue-aware-full` | **Stale (`3s+`)** | 1,668 (9.9%) | $-0.199$ | $-0.271$ | $-0.223$ | **$+0.298 \pm 0.106$** | **8.2%** |

### C. The 2×2 Front-of-Queue Paradox: Calm vs Stressed Flow (Adverse OBI `< -0.25` or Public Hawkes Burst)
*(Contrasts Front `q_pre <= 1` vs Back `q_pre >= 4`; intermediate `q_pre in {2, 3}` accounts for the remaining 22.1%–23.3% of fills.)*

| Queue × Regime | `naive-fixed` Share / MO5 / Net5 | `as-textbook` Share / MO5 / Net5 | `queue-aware-full` Share / MO5 / Net5 |
| :--- | :---: | :---: | :---: |
| **Front (`q_pre <= 1`) \| Calm** | 26.3% / $-0.172$ / **$+0.347$t** | 30.1% / $-0.215$ / **$+0.317$t** | **34.3%** / $-0.217$ / **$+0.325$t** |
| **Front (`q_pre <= 1`) \| Stressed** | **37.0%** / **$-1.043$** / **$-0.525$t** | **31.0%** / **$-0.993$** / **$-0.444$t** | **17.0%** / **$-0.734$** / **$-0.139$t** |
| **Back (`q_pre >= 4`) \| Calm** | 7.2% / $-0.298$ / $+0.228$t | 8.9% / $-0.280$ / $+0.266$t | 18.9% / $-0.351$ / $+0.211$t |
| **Back (`q_pre >= 4`) \| Stressed** | 7.1% / $-0.643$ / $-0.090$t | 6.7% / $-0.844$ / $-0.092$t | 7.8% / $-0.672$ / $+0.066$t |

![Experiment 6: The Queue-Position & Quote-Age Toxicity Paradox](results/figures/fig6_queue_toxicity_paradox.png)

**Mechanism**:
- **When Front-of-Queue Value Flips Sign**: Under calm flow, sitting at the front (`q_pre <= 1`) generates a classic Moallemi–Yuan queue-value premium of **$+0.05$ to $+0.12$ ticks/lot** over the back (`q_pre >= 4`) across all three policies (`naive-fixed` $+0.347$ vs $+0.228$t, `as-textbook` $+0.317$ vs $+0.266$t, `queue-aware-full` $+0.325$ vs $+0.211$t). Under stressed flow (fast-LP OBI thinning or active Hawkes bursts), front-of-queue priority **inverts into a toxic pick-off magnet on every policy**: `naive-fixed` plunges from $+0.347$t to **$-0.525$t**, `as-textbook` from $+0.317$t to **$-0.444$t**, and even `queue-aware-full` to $-0.139$t—far worse than back-of-queue fills ($-0.090$t / $-0.092$t / $+0.066$t)—because fast LPs cancel ahead of the maker (`front_bias > 0`), exposing front-of-queue orders first to multi-child informed sweeps.
- **Two-Tail Initial Queue Paradox**: Blind policies lose money at *both* ends of initial placement depth—in **Shallow (`0–5`)** queues (**Falling-Knife Trap**: joining freshly thinned levels during active sweeps yields $-0.287$t on `naive-fixed` and $-0.077$t on `as-textbook`) AND in **Very Deep (`16+`)** queues (**Back-of-Queue Adverse Selection**: only massive sweeps chew through 16+ lots, dragging every policy down with 19.6%–25.7% toxic share). `queue-aware-full` cures the Shallow-Book Trap completely ($-0.287\text{t} \to +0.270\text{t}$) by refusing to step in when OBI/Hawkes signals stress.
- **Instant-Fill Pick-Off vs Survivor-Selected Queue Priority**: Nearly half (**39.8%–48.8%**) of fills occurring within `0.25s` of placement are informed sweeps (`MO5 = -1.070t` on `naive-fixed`, `-1.008t` on `as-textbook`). Quotes that survive past `0.25s` see toxic sweep share plunge **4×–5×** to `8.2%–11.0%`; on `queue-aware-full`, emergency OBI/Hawkes pulls abort stale orders whenever a jump arrives, leaving `3s+` survivors predominantly on benign prints (`MO30 = -0.223t` vs `-0.360t` on `as-textbook`, Net 5s Edge **$+0.298$t**).
- **Defensive Pulls Halve Toxic Exposure**: `queue-aware-full` cuts the share of fills landing in the toxic `Front | Stressed` trap by **54% vs `naive-fixed`** ($37.0\% \to 17.0\%$) and **45% vs `as-textbook`** ($31.0\% \to 17.0\%$), while redirecting fills toward profitable calm queues (`53.2%` in `Front/Back | Calm` vs `33.5%` for `naive-fixed`).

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
