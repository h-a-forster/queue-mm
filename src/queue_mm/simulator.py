"""Continuous-time discrete-event FIFO LOB simulator with Hawkes flow, toxic sweeps, and latency.

Event types processed in exact chronological order via a min-heap:
1. Background aggressive Hawkes market orders (self- and cross-exciting buy/sell clusters).
2. Latent fair-value information jumps triggering rapid multi-child informed toxic sweeps
   and concurrent fast-LP stale-quote cancellations.
3. Background LP book-maintenance events (random benign limit arrivals/cancellations and
   book replenishment around fair value).
4. In-flight maker cancel/replace messages arriving after one-way order-entry latency ``latency_ms``.
5. Periodic maker quote-review heartbeats so decaying Hawkes states re-open pulled quotes.
"""

from __future__ import annotations

import heapq
import math
import random
from collections import deque
from dataclasses import dataclass

from queue_mm.accounting import PathAttribution, compute_path_attribution
from queue_mm.hawkes import BUY, SELL, BivariateHawkesProcess, HawkesParams, OnlineHawkesTracker
from queue_mm.lob import ASK, BID, FillEvent, IntegerTickLOB, RestingOrderView
from queue_mm.policies import MarketObservation, QuotePolicy

# Event type codes (processed in timestamp order; tie-break by seq)
_EVT_MAKER_ACTION = 0
_EVT_TOXIC_CHILD = 1
_EVT_INFO_JUMP = 2
_EVT_HAWKES_TRADE = 3
_EVT_LP_BOOK = 4
_EVT_HEARTBEAT = 5


@dataclass(frozen=True, slots=True)
class SimConfig:
    """Configuration for a single market-making simulation session."""

    horizon_s: float = 100.0
    tick_size: float = 0.01
    initial_mid_tick: int = 10_000
    num_levels: int = 6
    base_depth: int = 12
    maker_fee: float = -0.0001  # -$0.0001 rebate (-0.01 ticks) per lot
    taker_fee: float = 0.0030  # +$0.0030 fee (+0.30 ticks) per lot

    # Bivariate Hawkes background aggressive flow (stationary rate held fixed when sweeping rho)
    target_rate_per_side: float = 1.6  # aggressive orders / sec / side
    hawkes_rho: float = 0.60
    hawkes_beta: float = 1.6
    hawkes_self_share: float = 0.88
    hawkes_burn_in_s: float = 15.0

    # Benign aggressive order size & mild permanent impact
    benign_size_mean: float = 3.5
    benign_impact_per_lot: float = 0.030  # ticks per lot of aggressive flow

    # Latent fair-value diffusion & discrete informed jumps + toxic sweeps
    fair_diffusion_ticks_per_sqrt_s: float = 0.16
    jump_rate_per_s: float = 0.12  # ~12 informed jumps per 100s session
    jump_size_min_ticks: float = 1.8
    jump_size_max_ticks: float = 3.2
    sweep_children_min: int = 3
    sweep_children_max: int = 5
    sweep_child_mean_gap_s: float = 0.028  # ~28 ms between child orders
    sweep_child_size_min: int = 5
    sweep_child_size_max: int = 10

    # Background LP arrival/cancel cadence & maker heartbeat
    lp_event_rate_per_s: float = 4.5
    heartbeat_dt_s: float = 0.40

    # Maker cancel/replace propagation latency in milliseconds
    latency_ms: float = 5.0

    # Optional explicit calibrated Hawkes parameters (overrides symmetric from_target_rate)
    custom_hawkes_params: HawkesParams | None = None
    # Optional explicit parameters for the maker's public OnlineHawkesTracker (when None, uses
    # hawkes_params()). Setting this in counterfactuals (e.g. Poisson replay of a calibrated
    # policy) keeps the deployed detector active instead of leaking DGP alpha=0 as an oracle.
    tracker_hawkes_params: HawkesParams | None = None

    def hawkes_params(self) -> HawkesParams:
        if self.custom_hawkes_params is not None:
            return self.custom_hawkes_params
        return HawkesParams.from_target_rate(
            target_rate_per_side=self.target_rate_per_side,
            rho=self.hawkes_rho,
            beta=self.hawkes_beta,
            self_share=self.hawkes_self_share,
        )

    def resolved_tracker_params(self) -> HawkesParams:
        if self.tracker_hawkes_params is not None:
            return self.tracker_hawkes_params
        return self.hawkes_params()


def _sample_benign_size(mean: float, rng: random.Random) -> int:
    """Shifted geometric integer order size >= 1 with exact mean ``mean``."""
    p = 1.0 / max(mean, 1.0)
    u = max(1e-12, rng.random())
    return max(1, 1 + int(math.floor(math.log(u) / math.log(1.0 - p))) if p < 1.0 else 1)


def run_simulation(
    policy: QuotePolicy,
    config: SimConfig,
    seed: int,
    *,
    check_invariants: bool = False,
    record_fill_details: bool = False,
) -> PathAttribution:
    """Run one complete continuous-time FIFO LOB session and return exact P&L attribution."""
    # Dedicated deterministic sub-streams preserve exact Common Random Numbers (CRN)
    # across policies and latencies (and across regimes for jumps/LP):
    # background Hawkes flow, informed jumps/sweeps, LP book updates, fair-value diffusion,
    # background LP replenishment, and maker-conditional cancel-split draws each use
    # isolated streams so a maker's quote presence never perturbs background replenishment.
    rng_exog = random.Random(seed)
    rng_jumps = random.Random((seed ^ 0xD1B54A32D192ED03) & 0xFFFFFFFFFFFFFFFF)
    rng_lp = random.Random((seed ^ 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF)
    rng_diff = random.Random((seed ^ 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF)
    rng_book = random.Random((seed ^ 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF)
    rng_cancel_split = random.Random((seed ^ 0x517CC1B727220A95) & 0xFFFFFFFFFFFFFFFF)
    T = config.horizon_s
    latency_s = max(0.0, config.latency_ms) * 1e-3

    # 1. Pre-generate bivariate Hawkes aggressive order arrivals & sizes (exact Ogata thinning)
    h_params = config.hawkes_params()
    hawkes_events = BivariateHawkesProcess(h_params).simulate(
        T, rng_exog, burn_in=config.hawkes_burn_in_s
    )
    hawkes_with_sizes = [
        (t_ev, side, _sample_benign_size(config.benign_size_mean, rng_exog))
        for t_ev, side in hawkes_events
    ]

    # 2. Pre-generate Poisson information jumps and their exogenous toxic-sweep child schedules
    jump_records: list[tuple[float, int, float, list[tuple[float, int, int]]]] = []
    if config.jump_rate_per_s > 0.0:
        tj = 0.0
        while True:
            u = max(1e-15, rng_jumps.random())
            tj += -math.log(u) / config.jump_rate_per_s
            if tj >= T:
                break
            direction = BUY if rng_jumps.random() < 0.5 else SELL
            jump_mag = rng_jumps.uniform(config.jump_size_min_ticks, config.jump_size_max_ticks)
            n_children = rng_jumps.randint(config.sweep_children_min, config.sweep_children_max)
            children: list[tuple[float, int, int]] = []
            t_child = tj + rng_jumps.uniform(0.008, 0.016)  # 8-16 ms initial informed sweep arrival
            for child_idx in range(n_children):
                if t_child >= T:
                    break
                c_size = rng_jumps.randint(
                    config.sweep_child_size_min, config.sweep_child_size_max
                )
                if child_idx == 0:
                    c_size = max(3, c_size // 2)
                children.append((t_child, c_size, child_idx))
                u_gap = max(1e-12, rng_jumps.random())
                t_child += -math.log(u_gap) * config.sweep_child_mean_gap_s
            jump_records.append((tj, direction, jump_mag, children))

    # 3. Pre-generate background LP book-update events (Poisson) & random add/cancel payloads
    lp_records: list[tuple[float, int, bool, int]] = []
    if config.lp_event_rate_per_s > 0.0:
        tl = 0.0
        while True:
            u = max(1e-15, rng_lp.random())
            tl += -math.log(u) / config.lp_event_rate_per_s
            if tl >= T:
                break
            lp_side = BID if rng_lp.random() < 0.5 else ASK
            lp_is_add = rng_lp.random() < 0.5
            lp_qty = rng_lp.randint(2, 6)
            lp_records.append((tl, lp_side, lp_is_add, lp_qty))

    # 4. Initialize priority queue of discrete events: (time, seq, etype, payload)
    heap: list[tuple[float, int, int, object]] = []
    seq = 0

    for t_ev, side, qty in hawkes_with_sizes:
        heapq.heappush(heap, (t_ev, seq, _EVT_HAWKES_TRADE, (side, qty)))
        seq += 1
    for t_ev, direction, jump_mag, children in jump_records:
        heapq.heappush(heap, (t_ev, seq, _EVT_INFO_JUMP, (direction, jump_mag)))
        seq += 1
        for t_child, c_size, child_idx in children:
            heapq.heappush(heap, (t_child, seq, _EVT_TOXIC_CHILD, (direction, c_size, child_idx)))
            seq += 1
    for t_ev, lp_side, lp_is_add, lp_qty in lp_records:
        heapq.heappush(heap, (t_ev, seq, _EVT_LP_BOOK, (lp_side, lp_is_add, lp_qty)))
        seq += 1
    if config.heartbeat_dt_s > 0.0:
        th = config.heartbeat_dt_s
        while th < T:
            heapq.heappush(heap, (th, seq, _EVT_HEARTBEAT, None))
            seq += 1
            th += config.heartbeat_dt_s

    # 5. Initialize LOB, online Hawkes tracker (public tape only), and accounting state
    lob = IntegerTickLOB(
        initial_mid_tick=config.initial_mid_tick,
        tick_size=config.tick_size,
        num_levels=config.num_levels,
        base_depth=config.base_depth,
        maker_fee=config.maker_fee,
        taker_fee=config.taker_fee,
    )
    tracker_params = config.resolved_tracker_params()
    tracker = OnlineHawkesTracker(tracker_params)
    hawkes_baseline = (
        0.5 * tracker_params.stationary_total_intensity
        if (config.tracker_hawkes_params is not None or config.custom_hawkes_params is not None)
        else config.target_rate_per_side
    )

    fair_ticks = config.initial_mid_tick + 0.5
    last_fair_time = 0.0

    fills: list[FillEvent] = []
    inventory = 0
    max_abs_inventory = 0

    # Time-weighted inventory first & second moments for exact continuous-time inventory_std
    inv_t_last = 0.0
    inv_int_1 = 0.0
    inv_int_2 = 0.0

    # Exact mid-price history for exact post-fill markout lookups
    mid_times: list[float] = [0.0]
    mid_prices: list[float] = [lob.mid_price]

    # OMS in-flight order-ID pipeline per side (FIX OrigClOrdID -> ClOrdID semantics):
    # Maintains the exact FIFO queue of in-flight messages on the wire and simulates the
    # exchange's strict_order_id acceptance rule from current live LOB state so:
    # - Stale cancel/replace chains targeting a filled order drop immediately (no resurrection).
    # - Independent NewOrderSingle messages sent after a cancel remain tracked (no zombie orders).
    # - Partial fills immediately sync effective resting qty when no message is in flight.
    # - Hysteresis anchors on the committed wire target rather than ping-ponging to a doomed tick.
    next_cl_ord_id = 1
    bid_inflight: deque[tuple[int, int | None, int | None, tuple[int | None, int], float]] = deque()
    ask_inflight: deque[tuple[int, int | None, int | None, tuple[int | None, int], float]] = deque()
    eff_bid_id: int | None = None
    eff_bid_target: tuple[int | None, int] = (None, 0)
    eff_bid_sent_time = 0.0
    bid_live_in_flight = 0

    eff_ask_id: int | None = None
    eff_ask_target: tuple[int | None, int] = (None, 0)
    eff_ask_sent_time = 0.0
    ask_live_in_flight = 0

    def _sync_oms_side(side: int) -> None:
        nonlocal eff_bid_id, eff_bid_target, eff_bid_sent_time, bid_live_in_flight
        nonlocal eff_ask_id, eff_ask_target, eff_ask_sent_time, ask_live_in_flight
        live = lob.maker_bid if side == BID else lob.maker_ask
        q = bid_inflight if side == BID else ask_inflight
        cur_id = live.order_id if live is not None else None
        cur_target: tuple[int | None, int] = (
            (live.price, live.qty) if live is not None else (None, 0)
        )
        cur_sent = live.placed_time if live is not None else 0.0
        live_cnt = 0
        for _mseq, orig_id, new_id, target, sent_t in q:
            if orig_id == cur_id:
                cur_id = new_id
                cur_target = target
                cur_sent = sent_t
                live_cnt += 1
        if side == BID:
            eff_bid_id = cur_id
            eff_bid_target = cur_target
            eff_bid_sent_time = cur_sent
            bid_live_in_flight = live_cnt
        else:
            eff_ask_id = cur_id
            eff_ask_target = cur_target
            eff_ask_sent_time = cur_sent
            ask_live_in_flight = live_cnt

    def record_mid(t_now: float) -> None:
        m = lob.mid_price
        if m != mid_prices[-1]:
            mid_times.append(t_now)
            mid_prices.append(m)

    def advance_inventory_integral(t_now: float) -> None:
        nonlocal inv_t_last, inv_int_1, inv_int_2
        dt = t_now - inv_t_last
        if dt > 0.0:
            inv_int_1 += inventory * dt
            inv_int_2 += (inventory * inventory) * dt
            inv_t_last = t_now

    def advance_fair_diffusion(t_now: float) -> None:
        nonlocal fair_ticks, last_fair_time
        dt = t_now - last_fair_time
        if dt > 0.0:
            if config.fair_diffusion_ticks_per_sqrt_s > 0.0:
                fair_ticks += rng_diff.gauss(
                    0.0, config.fair_diffusion_ticks_per_sqrt_s * math.sqrt(dt)
                )
            last_fair_time = t_now

    def apply_fills(new_fills: list[FillEvent], t_now: float) -> None:
        nonlocal inventory, max_abs_inventory
        if not new_fills:
            return
        advance_inventory_integral(t_now)
        touched_bid = False
        touched_ask = False
        for f in new_fills:
            fills.append(f)
            inventory += f.side * f.qty
            abs_inv = abs(inventory)
            if abs_inv > max_abs_inventory:
                max_abs_inventory = abs_inv
            if f.is_maker:
                if f.side == BID:
                    touched_bid = True
                else:
                    touched_ask = True
        if touched_bid:
            _sync_oms_side(BID)
        if touched_ask:
            _sync_oms_side(ASK)

    def _effective_resting_view(side: int) -> RestingOrderView | None:
        if side == BID:
            if bid_live_in_flight == 0:
                return lob.maker_view(BID)
            p_eff, q_eff = eff_bid_target
            if p_eff is None or q_eff <= 0:
                return None
            return RestingOrderView(
                side=BID,
                price=p_eff,
                qty=q_eff,
                q_ahead=lob.bg_bids.get(p_eff, 0),
                q_behind=0,
                placed_time=eff_bid_sent_time,
            )
        if ask_live_in_flight == 0:
            return lob.maker_view(ASK)
        p_eff, q_eff = eff_ask_target
        if p_eff is None or q_eff <= 0:
            return None
        return RestingOrderView(
            side=ASK,
            price=p_eff,
            qty=q_eff,
            q_ahead=lob.bg_asks.get(p_eff, 0),
            q_behind=0,
            placed_time=eff_ask_sent_time,
        )

    def evaluate_maker(t_now: float) -> None:
        nonlocal seq, next_cl_ord_id
        lam_b, lam_s = tracker.decay_to(t_now)
        obi, micro = lob.obi_and_microprice()
        qb, qa = lob.top_depths()

        obs = MarketObservation(
            time=t_now,
            time_remaining=max(0.0, T - t_now),
            best_bid=lob.best_bid,
            best_ask=lob.best_ask,
            bid_depth=qb,
            ask_depth=qa,
            mid_ticks=lob.mid_ticks,
            microprice_ticks=micro,
            obi=obi,
            inventory=inventory,
            resting_bid=_effective_resting_view(BID),
            resting_ask=_effective_resting_view(ASK),
            hawkes_buy=lam_b,
            hawkes_sell=lam_s,
            hawkes_baseline=hawkes_baseline,
        )
        dec = policy.decide(obs)

        # Bid side dispatch
        desired_bid: tuple[int | None, int] = (
            (dec.bid_price, dec.bid_qty)
            if (dec.bid_price is not None and dec.bid_qty > 0)
            else (None, 0)
        )
        if desired_bid != eff_bid_target or (dec.force_replace_bid and desired_bid[0] is not None):
            orig_id = eff_bid_id
            new_id: int | None
            if desired_bid[0] is None:
                new_id = None
            else:
                new_id = next_cl_ord_id
                next_cl_ord_id += 1

            if latency_s <= 0.0:
                new_f = lob.place_or_replace_maker(
                    BID,
                    desired_bid[0],
                    desired_bid[1],
                    t_now,
                    force_replace=dec.force_replace_bid,
                    strict_order_id=True,
                    expected_order_id=orig_id,
                    order_id_override=new_id,
                )
                _sync_oms_side(BID)
                apply_fills(new_f, t_now)
                record_mid(t_now)
            else:
                arrive_t = t_now + latency_s
                if arrive_t < T:
                    msg_seq = seq
                    bid_inflight.append((msg_seq, orig_id, new_id, desired_bid, t_now))
                    _sync_oms_side(BID)
                    heapq.heappush(
                        heap,
                        (
                            arrive_t,
                            msg_seq,
                            _EVT_MAKER_ACTION,
                            (
                                BID,
                                desired_bid[0],
                                desired_bid[1],
                                dec.force_replace_bid,
                                orig_id,
                                new_id,
                                msg_seq,
                            ),
                        ),
                    )
                    seq += 1

        # Ask side dispatch
        desired_ask: tuple[int | None, int] = (
            (dec.ask_price, dec.ask_qty)
            if (dec.ask_price is not None and dec.ask_qty > 0)
            else (None, 0)
        )
        if desired_ask != eff_ask_target or (dec.force_replace_ask and desired_ask[0] is not None):
            orig_id = eff_ask_id
            if desired_ask[0] is None:
                new_id = None
            else:
                new_id = next_cl_ord_id
                next_cl_ord_id += 1

            if latency_s <= 0.0:
                new_f = lob.place_or_replace_maker(
                    ASK,
                    desired_ask[0],
                    desired_ask[1],
                    t_now,
                    force_replace=dec.force_replace_ask,
                    strict_order_id=True,
                    expected_order_id=orig_id,
                    order_id_override=new_id,
                )
                _sync_oms_side(ASK)
                apply_fills(new_f, t_now)
                record_mid(t_now)
            else:
                arrive_t = t_now + latency_s
                if arrive_t < T:
                    msg_seq = seq
                    ask_inflight.append((msg_seq, orig_id, new_id, desired_ask, t_now))
                    _sync_oms_side(ASK)
                    heapq.heappush(
                        heap,
                        (
                            arrive_t,
                            msg_seq,
                            _EVT_MAKER_ACTION,
                            (
                                ASK,
                                desired_ask[0],
                                desired_ask[1],
                                dec.force_replace_ask,
                                orig_id,
                                new_id,
                                msg_seq,
                            ),
                        ),
                    )
                    seq += 1

    # Initial quotes placed at t = 0
    evaluate_maker(0.0)

    # 6. Main event loop
    while heap:
        t_now, _ev_seq, etype, payload = heapq.heappop(heap)
        if t_now >= T:
            break

        # Advance exogenous fair-value diffusion ONLY on exogenous events so maker actions
        # never perturb the shared Brownian sample path across compared policies/latencies.
        if etype != _EVT_MAKER_ACTION:
            advance_fair_diffusion(t_now)

        if etype == _EVT_MAKER_ACTION:
            side, price, qty, force_rep, orig_id, new_id, msg_seq = payload  # type: ignore[misc]
            new_f = lob.place_or_replace_maker(
                side,
                price,
                qty,
                t_now,
                force_replace=force_rep,
                strict_order_id=True,
                expected_order_id=orig_id,
                order_id_override=new_id,
            )
            q_side = bid_inflight if side == BID else ask_inflight
            if q_side and q_side[0][0] == msg_seq:
                q_side.popleft()
            _sync_oms_side(side)
            apply_fills(new_f, t_now)
            record_mid(t_now)

        elif etype == _EVT_HAWKES_TRADE:
            aggressor_side, qty = payload  # type: ignore[misc]
            lam_b_pre, lam_s_pre = tracker.decay_to(t_now)
            att_lam = lam_b_pre if aggressor_side == BUY else lam_s_pre
            in_burst = att_lam >= 1.65 * max(hawkes_baseline, 0.25)
            obi_pre, _ = lob.obi_and_microprice()
            new_f = lob.execute_market_order(
                aggressor_side,
                qty,
                t_now,
                is_toxic_sweep=False,
                in_hawkes_burst=in_burst,
                obi_before_trade=obi_pre,
            )
            apply_fills(new_f, t_now)
            # Mild permanent impact from aggressive order flow
            fair_ticks += aggressor_side * config.benign_impact_per_lot * qty
            # Public trade tape updates maker's online Hawkes intensity tracker (uniform public weight)
            tracker.observe_trade(t_now, aggressor_side, weight=1.0)
            record_mid(t_now)
            evaluate_maker(t_now)

        elif etype == _EVT_INFO_JUMP:
            direction, jump_mag = payload  # type: ignore[misc]
            fair_ticks += direction * jump_mag

            # Fast co-located background LPs immediately cancel a fraction of their stale
            # top-of-book liquidity on the attacked side (keeping >= 2 bg lots so the touch
            # price & mid do NOT jump before the sweep hits, while OBI flips sharply!).
            attacked_side = ASK if direction == BUY else BID
            bg_book = lob.bg_asks if attacked_side == ASK else lob.bg_bids
            did_public_pull = False
            if bg_book:
                attacked_price = min(bg_book) if attacked_side == ASK else max(bg_book)
                bg_top = bg_book.get(attacked_price, 0)
                if bg_top > 3:
                    pull_q = max(1, int(round((bg_top - 2) * 0.72)))
                    cancelled = lob.cancel_background_limit(
                        attacked_side,
                        attacked_price,
                        pull_q,
                        rng_cancel_split,
                        front_bias=0.45,
                    )
                    did_public_pull = cancelled > 0

            # Strictly causal: wake up the maker ONLY if a public LOB cancellation occurred.
            if did_public_pull:
                record_mid(t_now)
                evaluate_maker(t_now)

        elif etype == _EVT_TOXIC_CHILD:
            direction, c_size, child_idx = payload  # type: ignore[misc]
            lam_b_pre, lam_s_pre = tracker.decay_to(t_now)
            att_lam = lam_b_pre if direction == BUY else lam_s_pre
            in_burst = att_lam >= 1.65 * max(hawkes_baseline, 0.25)
            obi_pre, _ = lob.obi_and_microprice()
            new_f = lob.execute_market_order(
                direction,
                c_size,
                t_now,
                is_toxic_sweep=True,
                in_hawkes_burst=in_burst,
                obi_before_trade=obi_pre,
            )
            apply_fills(new_f, t_now)
            # Informed sweep prints appear on public tape identically to any other aggressive trade
            tracker.observe_trade(t_now, direction, weight=1.0)
            # After child trade hits, background LPs pull remaining stale quotes and re-quote around new fair
            lob.replenish_around_fair(
                fair_ticks,
                rng_book,
                stale_pull_frac=0.45 if child_idx == 0 else 0.70,
                front_bias=0.40,
                cancel_rng=rng_cancel_split,
            )
            record_mid(t_now)
            evaluate_maker(t_now)

        elif etype == _EVT_LP_BOOK:
            # Random benign top-of-book liquidity arrival/cancellation creating genuine OBI noise
            side, lp_is_add, lp_qty = payload  # type: ignore[misc]
            best_p = lob.best_bid if side == BID else lob.best_ask
            if lp_is_add:
                lob.add_background_limit(side, best_p, lp_qty)
            else:
                lob.cancel_background_limit(
                    side, best_p, lp_qty, rng_cancel_split, front_bias=0.0
                )
            lob.replenish_around_fair(
                fair_ticks,
                rng_book,
                stale_pull_frac=0.35,
                front_bias=0.10,
                cancel_rng=rng_cancel_split,
            )
            record_mid(t_now)
            evaluate_maker(t_now)

        elif etype == _EVT_HEARTBEAT:
            lob.replenish_around_fair(
                fair_ticks,
                rng_book,
                stale_pull_frac=0.30,
                front_bias=0.0,
                cancel_rng=rng_cancel_split,
            )
            record_mid(t_now)
            evaluate_maker(t_now)

        if check_invariants:
            lob.assert_invariants()

    # Finalize terminal mid and continuous-time inventory variance
    advance_inventory_integral(T)
    if mid_times[-1] < T:
        mid_times.append(T)
        mid_prices.append(lob.mid_price)

    inv_mean = inv_int_1 / T if T > 0.0 else 0.0
    inv_var = max(0.0, (inv_int_2 / T if T > 0.0 else 0.0) - inv_mean * inv_mean)
    inventory_std = math.sqrt(inv_var)

    return compute_path_attribution(
        fills=fills,
        mid_times=mid_times,
        mid_prices=mid_prices,
        horizon_T=T,
        tick_size=config.tick_size,
        inventory_std=inventory_std,
        max_abs_inventory=max_abs_inventory,
        cancel_replace_count=lob.cancel_replace_count,
        queue_resets_same_price=lob.queue_resets_same_price,
        cancel_count=lob.cancel_count,
        record_fill_details=record_fill_details,
    )
