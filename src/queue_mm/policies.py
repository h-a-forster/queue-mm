"""Five market-making quoting policies observing ONLY public LOB & trade-tape state.

Policies (strictly forbidden from reading latent fair value V_t):
1. ``naive-fixed``     : symmetric fixed-offset touch quoter (no skew, no OBI, no Hawkes, no hysteresis).
2. ``as-textbook``     : Avellaneda-Stoikov (2008) mid-price reservation & optimal spread (queue/Hawkes blind).
3. ``obi-skew``        : microprice / OBI anchor + inventory skew (no Hawkes defense, no sticky queue).
4. ``hawkes-toxic``    : microprice + inventory skew + online Hawkes intensity imbalance widener/skew.
5. ``queue-aware-full``: sticky-queue hysteresis + queue-position bonus + OBI microprice
                         + online Hawkes defensive pull + inventory skew + hard inventory cap.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from queue_mm.lob import RestingOrderView


@dataclass(frozen=True, slots=True)
class MarketObservation:
    """Public market data & maker's own private state passed to quoting policies."""

    time: float
    time_remaining: float
    best_bid: int
    best_ask: int
    bid_depth: int
    ask_depth: int
    mid_ticks: float
    microprice_ticks: float
    obi: float
    inventory: int
    resting_bid: RestingOrderView | None
    resting_ask: RestingOrderView | None
    hawkes_buy: float
    hawkes_sell: float
    hawkes_baseline: float  # stationary mean intensity per side


@dataclass(frozen=True, slots=True)
class QuoteDecision:
    """Desired passive bid/ask quotes for the maker."""

    bid_price: int | None
    bid_qty: int
    ask_price: int | None
    ask_qty: int
    force_replace_bid: bool = False
    force_replace_ask: bool = False


class QuotePolicy:
    """Base interface for quoting policies."""

    name: str = "base"

    def decide(self, obs: MarketObservation) -> QuoteDecision:
        raise NotImplementedError


def _apply_hysteresis_bid(
    target_bid_cont: float,
    resting: RestingOrderView | None,
    hysteresis: float,
    best_ask: int,
    *,
    emergency_pull: bool = False,
) -> tuple[int, bool]:
    """Map continuous desired bid to integer tick with sticky-queue hysteresis.

    When resting at integer tick ``p_curr``:
    - If ``emergency_pull`` is True, immediately re-quote to ``floor(target_bid_cont)``.
    - If ``hysteresis <= 0``, re-quote whenever ``floor(target_bid_cont) != p_curr``
      (and even small jitter across an integer boundary causes cancel/replace churn).
    - Otherwise hold ``p_curr`` whenever ``p_curr - hysteresis <= target_bid_cont < p_curr + 1 + hysteresis``.
    """
    cand = min(int(math.floor(target_bid_cont)), best_ask - 1)
    if resting is None or emergency_pull:
        return cand, False
    p_curr = resting.price
    if p_curr >= best_ask:
        return cand, False
    if hysteresis <= 0.0:
        return cand, False
    # Retreat if target dropped more than h below resting quote; step up only if target >= p_curr + 1 + h
    if (p_curr - target_bid_cont) > hysteresis or (target_bid_cont - p_curr) >= (1.0 + hysteresis):
        return cand, False
    return p_curr, False


def _apply_hysteresis_ask(
    target_ask_cont: float,
    resting: RestingOrderView | None,
    hysteresis: float,
    best_bid: int,
    *,
    emergency_pull: bool = False,
) -> tuple[int, bool]:
    """Symmetric sticky-queue hysteresis for resting ask orders."""
    cand = max(int(math.ceil(target_ask_cont)), best_bid + 1)
    if resting is None or emergency_pull:
        return cand, False
    p_curr = resting.price
    if p_curr <= best_bid:
        return cand, False
    if hysteresis <= 0.0:
        return cand, False
    if (target_ask_cont - p_curr) > hysteresis or (p_curr - target_ask_cont) >= (1.0 + hysteresis):
        return cand, False
    return p_curr, False


class NaiveFixedPolicy(QuotePolicy):
    """Symmetric touch quoter blind to inventory, OBI, Hawkes clustering, and queue priority."""

    name = "naive-fixed"

    def __init__(self, quote_size: int = 1, half_spread_ticks: float = 0.5) -> None:
        self.quote_size = quote_size
        self.half_spread_ticks = half_spread_ticks

    def decide(self, obs: MarketObservation) -> QuoteDecision:
        bid_p = min(int(math.floor(obs.mid_ticks - self.half_spread_ticks)), obs.best_ask - 1)
        ask_p = max(int(math.ceil(obs.mid_ticks + self.half_spread_ticks)), obs.best_bid + 1)
        return QuoteDecision(bid_p, self.quote_size, ask_p, self.quote_size)


class AvellanedaStoikovPolicy(QuotePolicy):
    """Textbook Avellaneda-Stoikov (2008) quoter calibrated to mid-price Poisson flow.

    Reservation price: r_t = m_t - q_t * gamma * sigma^2 * tau
    Half-spread:       d_t = 0.5 * gamma * sigma^2 * tau + (1/gamma) * ln(1 + gamma / kappa)

    Calibrated to the stationary Poisson baseline (rho = 0, no informed sweeps), so it
    quotes actively near the touch with moderate Poisson-optimal inventory skew, while
    remaining blind to OBI/microprice, Hawkes clustering, and FIFO queue-priority churn.
    """

    name = "as-textbook"

    def __init__(
        self,
        quote_size: int = 1,
        gamma: float = 0.04,
        sigma_ticks: float = 0.30,
        kappa: float = 2.1,
        horizon_cap_s: float = 15.0,
    ) -> None:
        self.quote_size = quote_size
        self.gamma = gamma
        self.sigma_ticks = sigma_ticks
        self.kappa = kappa
        self.horizon_cap_s = horizon_cap_s

    def decide(self, obs: MarketObservation) -> QuoteDecision:
        tau = min(max(obs.time_remaining, 0.5), self.horizon_cap_s)
        var_term = self.gamma * (self.sigma_ticks**2) * tau
        reservation = obs.mid_ticks - obs.inventory * var_term
        half_spread = 0.5 * var_term + (1.0 / self.gamma) * math.log(1.0 + self.gamma / self.kappa)
        half_spread = max(0.5, min(half_spread, 3.0))

        bid_p = min(int(math.floor(reservation - half_spread)), obs.best_ask - 1)
        ask_p = max(int(math.ceil(reservation + half_spread)), obs.best_bid + 1)
        return QuoteDecision(bid_p, self.quote_size, ask_p, self.quote_size)


class OBISkewPolicy(QuotePolicy):
    """Microprice / Order-Book-Imbalance anchor with inventory skew (no Hawkes, no hysteresis)."""

    name = "obi-skew"

    def __init__(
        self,
        quote_size: int = 1,
        obi_weight: float = 0.40,
        inv_skew_per_lot: float = 0.11,
        base_half_spread: float = 0.35,
        obi_widen_threshold: float = 0.42,
        obi_widen_slope: float = 1.9,
        hysteresis: float = 0.0,
        max_inventory: int | None = None,
    ) -> None:
        self.quote_size = quote_size
        self.obi_weight = obi_weight
        self.inv_skew_per_lot = inv_skew_per_lot
        self.base_half_spread = base_half_spread
        self.obi_widen_threshold = obi_widen_threshold
        self.obi_widen_slope = obi_widen_slope
        self.hysteresis = hysteresis
        self.max_inventory = max_inventory

    def decide(self, obs: MarketObservation) -> QuoteDecision:
        fair_est = obs.microprice_ticks + self.obi_weight * obs.obi
        reservation = fair_est - self.inv_skew_per_lot * obs.inventory

        # Widen defensively only when top-of-book imbalance becomes clearly one-sided
        ask_widen = max(0.0, obs.obi - self.obi_widen_threshold) * self.obi_widen_slope
        bid_widen = max(0.0, -obs.obi - self.obi_widen_threshold) * self.obi_widen_slope

        target_bid = reservation - self.base_half_spread - bid_widen
        target_ask = reservation + self.base_half_spread + ask_widen

        bid_p, _ = _apply_hysteresis_bid(target_bid, obs.resting_bid, self.hysteresis, obs.best_ask)
        ask_p, _ = _apply_hysteresis_ask(target_ask, obs.resting_ask, self.hysteresis, obs.best_bid)

        bid_q = self.quote_size
        ask_q = self.quote_size
        if self.max_inventory is not None:
            if obs.inventory >= self.max_inventory:
                bid_q = 0
            if obs.inventory <= -self.max_inventory:
                ask_q = 0

        return QuoteDecision(
            bid_price=bid_p if bid_q > 0 else None,
            bid_qty=bid_q,
            ask_price=ask_p if ask_q > 0 else None,
            ask_qty=ask_q,
        )


class HawkesToxicPolicy(QuotePolicy):
    """Microprice + inventory skew + online Hawkes intensity imbalance defense (zero hysteresis)."""

    name = "hawkes-toxic"

    def __init__(
        self,
        quote_size: int = 1,
        obi_weight: float = 0.40,
        inv_skew_per_lot: float = 0.12,
        base_half_spread: float = 0.35,
        hawkes_skew_weight: float = 0.35,
        hawkes_widen_threshold: float = 1.60,
        hawkes_widen_slope: float = 0.75,
        hawkes_pull_ratio: float = 2.30,
        obi_pull_threshold: float = 0.60,
    ) -> None:
        self.quote_size = quote_size
        self.obi_weight = obi_weight
        self.inv_skew_per_lot = inv_skew_per_lot
        self.base_half_spread = base_half_spread
        self.hawkes_skew_weight = hawkes_skew_weight
        self.hawkes_widen_threshold = hawkes_widen_threshold
        self.hawkes_widen_slope = hawkes_widen_slope
        self.hawkes_pull_ratio = hawkes_pull_ratio
        self.obi_pull_threshold = obi_pull_threshold

    def decide(self, obs: MarketObservation) -> QuoteDecision:
        base = max(obs.hawkes_baseline, 0.25)
        buy_ratio = obs.hawkes_buy / base
        sell_ratio = obs.hawkes_sell / base
        buy_surge = max(0.0, buy_ratio - self.hawkes_widen_threshold)
        sell_surge = max(0.0, sell_ratio - self.hawkes_widen_threshold)
        flow_imbalance = (obs.hawkes_buy - obs.hawkes_sell) / (obs.hawkes_buy + obs.hawkes_sell + 1e-9)

        fair_est = (
            obs.microprice_ticks
            + self.obi_weight * obs.obi
            + self.hawkes_skew_weight * flow_imbalance
        )
        reservation = fair_est - self.inv_skew_per_lot * obs.inventory

        # Asymmetric widening only on genuinely elevated Hawkes / OBI pressure
        ask_widen = self.hawkes_widen_slope * buy_surge + max(0.0, obs.obi - 0.42) * 1.8
        bid_widen = self.hawkes_widen_slope * sell_surge + max(0.0, -obs.obi - 0.42) * 1.8

        target_bid = reservation - self.base_half_spread - bid_widen
        target_ask = reservation + self.base_half_spread + ask_widen

        # Pull attacked side during acute directional Hawkes/OBI sweeps
        pull_ask = (
            (buy_ratio >= self.hawkes_pull_ratio and obs.hawkes_buy > 1.35 * obs.hawkes_sell)
            or (obs.obi >= self.obi_pull_threshold)
        )
        pull_bid = (
            (sell_ratio >= self.hawkes_pull_ratio and obs.hawkes_sell > 1.35 * obs.hawkes_buy)
            or (obs.obi <= -self.obi_pull_threshold)
        )

        bid_p = None if pull_bid else min(int(math.floor(target_bid)), obs.best_ask - 1)
        ask_p = None if pull_ask else max(int(math.ceil(target_ask)), obs.best_bid + 1)

        return QuoteDecision(
            bid_price=bid_p,
            bid_qty=self.quote_size if bid_p is not None else 0,
            ask_price=ask_p,
            ask_qty=self.quote_size if ask_p is not None else 0,
        )


class QueueAwareFullPolicy(QuotePolicy):
    """Full queue-priority-aware market maker:

    - OBI microprice anchor + inventory skew
    - Online Hawkes intensity imbalance widener & emergency defensive pull
    - Sticky-queue hysteresis ``hysteresis`` (+ front-of-queue retention bonus when benign)
    - Hard inventory cap ``max_inventory`` to bound tail inventory risk
    """

    name = "queue-aware-full"

    def __init__(
        self,
        quote_size: int = 1,
        obi_weight: float = 0.40,
        inv_skew_per_lot: float = 0.14,
        base_half_spread: float = 0.35,
        hawkes_skew_weight: float = 0.35,
        hawkes_widen_threshold: float = 1.60,
        hawkes_widen_slope: float = 0.75,
        hawkes_pull_ratio: float = 2.30,
        obi_pull_threshold: float = 0.60,
        hysteresis: float = 0.45,
        front_queue_bonus: float = 0.25,
        max_inventory: int = 6,
        allow_emergency_override: bool = True,
    ) -> None:
        self.quote_size = quote_size
        self.obi_weight = obi_weight
        self.inv_skew_per_lot = inv_skew_per_lot
        self.base_half_spread = base_half_spread
        self.hawkes_skew_weight = hawkes_skew_weight
        self.hawkes_widen_threshold = hawkes_widen_threshold
        self.hawkes_widen_slope = hawkes_widen_slope
        self.hawkes_pull_ratio = hawkes_pull_ratio
        self.obi_pull_threshold = obi_pull_threshold
        self.hysteresis = hysteresis
        self.front_queue_bonus = front_queue_bonus
        self.max_inventory = max_inventory
        self.allow_emergency_override = allow_emergency_override

    def decide(self, obs: MarketObservation) -> QuoteDecision:
        base = max(obs.hawkes_baseline, 0.25)
        buy_ratio = obs.hawkes_buy / base
        sell_ratio = obs.hawkes_sell / base
        buy_surge = max(0.0, buy_ratio - self.hawkes_widen_threshold)
        sell_surge = max(0.0, sell_ratio - self.hawkes_widen_threshold)
        flow_imbalance = (obs.hawkes_buy - obs.hawkes_sell) / (obs.hawkes_buy + obs.hawkes_sell + 1e-9)

        fair_est = (
            obs.microprice_ticks
            + self.obi_weight * obs.obi
            + self.hawkes_skew_weight * flow_imbalance
        )
        reservation = fair_est - self.inv_skew_per_lot * obs.inventory

        ask_widen = self.hawkes_widen_slope * buy_surge + max(0.0, obs.obi - 0.42) * 1.8
        bid_widen = self.hawkes_widen_slope * sell_surge + max(0.0, -obs.obi - 0.42) * 1.8

        target_bid = reservation - self.base_half_spread - bid_widen
        target_ask = reservation + self.base_half_spread + ask_widen

        # Toxicity alarms: acute buy-side attack threatens ask; sell-side attack threatens bid
        ask_toxic_alarm = (
            (buy_ratio >= self.hawkes_pull_ratio and obs.hawkes_buy > 1.35 * obs.hawkes_sell)
            or (obs.obi >= self.obi_pull_threshold)
        )
        bid_toxic_alarm = (
            (sell_ratio >= self.hawkes_pull_ratio and obs.hawkes_sell > 1.35 * obs.hawkes_buy)
            or (obs.obi <= -self.obi_pull_threshold)
        )

        # Effective hysteresis: preserve front-of-queue priority strictly during benign flow;
        # when allow_emergency_override is True, drop hysteresis to 0 on the attacked side
        # as soon as OBI or Hawkes widening pressure builds so stale front-of-queue quotes
        # step back immediately rather than getting swept.
        bid_under_pressure = self.allow_emergency_override and (bid_widen > 0.15 or bid_toxic_alarm)
        ask_under_pressure = self.allow_emergency_override and (ask_widen > 0.15 or ask_toxic_alarm)

        if bid_under_pressure:
            bid_h = 0.0
        else:
            bid_h = self.hysteresis
            if obs.resting_bid is not None and self.hysteresis > 0.0:
                bid_h += self.front_queue_bonus * (1.0 - obs.resting_bid.queue_fraction)

        if ask_under_pressure:
            ask_h = 0.0
        else:
            ask_h = self.hysteresis
            if obs.resting_ask is not None and self.hysteresis > 0.0:
                ask_h += self.front_queue_bonus * (1.0 - obs.resting_ask.queue_fraction)

        # Hard inventory cap stops quoting the risk-increasing side
        if obs.inventory >= self.max_inventory:
            bid_p: int | None = None
            bid_q = 0
        elif self.allow_emergency_override and bid_toxic_alarm:
            bid_p = None
            bid_q = 0
        else:
            bid_p, _ = _apply_hysteresis_bid(
                target_bid,
                obs.resting_bid,
                bid_h,
                obs.best_ask,
                emergency_pull=False,
            )
            bid_q = self.quote_size

        if obs.inventory <= -self.max_inventory:
            ask_p: int | None = None
            ask_q = 0
        elif self.allow_emergency_override and ask_toxic_alarm:
            ask_p = None
            ask_q = 0
        else:
            ask_p, _ = _apply_hysteresis_ask(
                target_ask,
                obs.resting_ask,
                ask_h,
                obs.best_bid,
                emergency_pull=False,
            )
            ask_q = self.quote_size

        return QuoteDecision(bid_price=bid_p, bid_qty=bid_q, ask_price=ask_p, ask_qty=ask_q)


def make_policy(name: str, **kwargs: object) -> QuotePolicy:
    """Factory for the 5 benchmark quoting policies."""
    registry: dict[str, type[QuotePolicy]] = {
        "naive-fixed": NaiveFixedPolicy,
        "as-textbook": AvellanedaStoikovPolicy,
        "obi-skew": OBISkewPolicy,
        "hawkes-toxic": HawkesToxicPolicy,
        "queue-aware-full": QueueAwareFullPolicy,
    }
    if name not in registry:
        raise ValueError(f"Unknown policy {name!r}; expected one of {sorted(registry)}")
    return registry[name](**kwargs)  # type: ignore[arg-type]
