"""Integer-tick multi-level FIFO Price-Time Priority Limit Order Book.

Explicitly tracks ``q_ahead`` and ``q_behind`` for resting maker orders so that:
- Passive queue priority is earned by resting untouched while ahead volume trades or cancels.
- Cancelling and re-quoting (even at the exact same tick) resets the order to the back of the queue.
- Aggressive market orders sweep levels strictly in price-time priority (ahead -> maker -> behind).
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

BID: int = 1
ASK: int = -1


def _sample_cancel_ahead(
    q_ahead: int,
    q_behind: int,
    cancel_qty: int,
    rng: random.Random,
    *,
    front_bias: float = 0.0,
) -> int:
    """Exact without-replacement sampler for background cancellations ahead of the maker.

    When ``front_bias == 0.0``, this is exact ``Hypergeometric(q_ahead + q_behind, q_ahead, cancel_qty)``
    with zero clamping bias. When ``front_bias > 0.0``, each cancelled unit drawn without
    replacement tilts its selection probability toward ``q_ahead`` while strictly respecting
    remaining counts ``(rem_ahead, rem_behind)``.
    """
    if cancel_qty <= 0 or q_ahead <= 0:
        return 0
    cancel_qty = min(cancel_qty, q_ahead + max(0, q_behind))
    if q_behind <= 0:
        return min(cancel_qty, q_ahead)
    front_bias = min(1.0, max(0.0, front_bias))
    rem_ahead = q_ahead
    rem_behind = q_behind
    c_ahead = 0
    for _ in range(cancel_qty):
        if rem_ahead == 0:
            break
        if rem_behind == 0:
            c_ahead += cancel_qty - (q_ahead - rem_ahead) - (q_behind - rem_behind)
            break
        p_ahead = rem_ahead / (rem_ahead + rem_behind)
        if front_bias > 0.0:
            p_ahead = min(1.0, p_ahead + front_bias * (1.0 - p_ahead))
        if rng.random() < p_ahead:
            c_ahead += 1
            rem_ahead -= 1
        else:
            rem_behind -= 1
    return c_ahead


@dataclass(slots=True)
class RestingOrder:
    """A maker's single resting passive limit order with exact FIFO queue state."""

    order_id: int
    side: int  # BID (+1) or ASK (-1)
    price: int  # integer tick
    qty: int
    q_ahead: int
    q_behind: int
    placed_time: float
    initial_q_ahead: int
    initial_level_depth: int = 0

    @property
    def queue_fraction(self) -> float:
        """Fraction of total volume at this level strictly ahead of the maker (0 = front)."""
        total = self.q_ahead + self.qty + self.q_behind
        if total <= 0:
            return 0.0
        return self.q_ahead / total


@dataclass(frozen=True, slots=True)
class RestingOrderView:
    """Read-only snapshot of a resting maker order exposed to quoting policies."""

    side: int
    price: int
    qty: int
    q_ahead: int
    q_behind: int
    placed_time: float

    @property
    def queue_fraction(self) -> float:
        total = self.q_ahead + self.qty + self.q_behind
        return self.q_ahead / total if total > 0 else 0.0


@dataclass(frozen=True, slots=True)
class FillEvent:
    """Immutable record of a maker fill (passive maker or crossing taker)."""

    time: float
    side: int  # +1 if maker bought, -1 if maker sold
    price_tick: int
    price: float  # dollars = price_tick * tick_size
    qty: int
    mid_before_ticks: float
    mid_before: float  # dollars = mid_before_ticks * tick_size
    is_maker: bool
    fee: float  # dollars: positive = paid, negative = rebate earned
    is_toxic_sweep: bool = False
    q_ahead_at_place: int = 0
    level_depth_at_place: int = 0
    q_ahead_before_trade: int = 0
    q_behind_at_fill: int = 0
    quote_age_s: float = 0.0
    in_hawkes_burst: bool = False
    obi_before_trade: float = 0.0


class IntegerTickLOB:
    """Multi-level integer-tick FIFO LOB with exact maker queue-position tracking.

    Invariant:
        For each active maker order at ``(side, p)``,
        ``order.q_ahead + order.q_behind == bg_book.get(p, 0)``.
    """

    def __init__(
        self,
        initial_mid_tick: int = 10_000,
        tick_size: float = 0.01,
        num_levels: int = 6,
        base_depth: int = 14,
        maker_fee: float = -0.0005,
        taker_fee: float = 0.0030,
    ) -> None:
        self.tick_size = float(tick_size)
        self.num_levels = int(num_levels)
        self.base_depth = int(base_depth)
        self.maker_fee = float(maker_fee)
        self.taker_fee = float(taker_fee)
        if not math.isfinite(self.tick_size) or self.tick_size <= 0.0:
            raise ValueError(f"tick_size must be finite and positive, got {tick_size}")
        if self.num_levels < 1:
            raise ValueError(f"num_levels must be >= 1, got {num_levels}")
        if self.base_depth < 1:
            raise ValueError(f"base_depth must be >= 1, got {base_depth}")

        self.bg_bids: dict[int, int] = {}
        self.bg_asks: dict[int, int] = {}
        self.maker_bid: RestingOrder | None = None
        self.maker_ask: RestingOrder | None = None

        self._next_order_id = 1
        self.cancel_replace_count = 0
        self.cancel_count = 0
        self.queue_resets_same_price = 0

        # Initialize symmetric book with 1-tick spread: best_bid = initial_mid_tick, best_ask = +1
        for lvl in range(self.num_levels):
            depth = self.base_depth + 2 * lvl
            self.bg_bids[initial_mid_tick - lvl] = depth
            self.bg_asks[initial_mid_tick + 1 + lvl] = depth

    # ------------------------------------------------------------------
    # Book views & invariants
    # ------------------------------------------------------------------
    @property
    def best_bid(self) -> int:
        best = max(self.bg_bids) if self.bg_bids else -10**9
        if self.maker_bid is not None and self.maker_bid.price > best:
            best = self.maker_bid.price
        return best

    @property
    def best_ask(self) -> int:
        best = min(self.bg_asks) if self.bg_asks else 10**9
        if self.maker_ask is not None and self.maker_ask.price < best:
            best = self.maker_ask.price
        return best

    @property
    def spread_ticks(self) -> int:
        return self.best_ask - self.best_bid

    @property
    def mid_ticks(self) -> float:
        return 0.5 * (self.best_bid + self.best_ask)

    @property
    def mid_price(self) -> float:
        return self.mid_ticks * self.tick_size

    def level_depth(self, side: int, price: int) -> int:
        """Total displayed quantity (background + maker) at ``(side, price)``."""
        if side == BID:
            qty = self.bg_bids.get(price, 0)
            if self.maker_bid is not None and self.maker_bid.price == price:
                qty += self.maker_bid.qty
            return qty
        qty = self.bg_asks.get(price, 0)
        if self.maker_ask is not None and self.maker_ask.price == price:
            qty += self.maker_ask.qty
        return qty

    def top_depths(self) -> tuple[int, int]:
        """Top-of-book total quantities ``(bid_depth, ask_depth)``."""
        return self.level_depth(BID, self.best_bid), self.level_depth(ASK, self.best_ask)

    def obi_and_microprice(self) -> tuple[float, float]:
        """Compute top-of-book Order Book Imbalance and weighted microprice (in ticks)."""
        bb = self.best_bid
        ba = self.best_ask
        qb = self.level_depth(BID, bb)
        qa = self.level_depth(ASK, ba)
        tot = qb + qa
        if tot <= 0:
            return 0.0, 0.5 * (bb + ba)
        obi = (qb - qa) / tot
        microprice = (bb * qa + ba * qb) / tot
        return obi, microprice

    def maker_view(self, side: int) -> RestingOrderView | None:
        order = self.maker_bid if side == BID else self.maker_ask
        if order is None:
            return None
        return RestingOrderView(
            side=order.side,
            price=order.price,
            qty=order.qty,
            q_ahead=order.q_ahead,
            q_behind=order.q_behind,
            placed_time=order.placed_time,
        )

    def assert_invariants(self) -> None:
        """Assert exact FIFO queue-accounting and non-crossed book invariants."""
        bb = self.best_bid
        ba = self.best_ask
        assert bb < ba, f"Crossed book: best_bid={bb} >= best_ask={ba}"
        for p, v in self.bg_bids.items():
            assert v > 0, f"Non-positive bg_bids[{p}]={v}"
        for p, v in self.bg_asks.items():
            assert v > 0, f"Non-positive bg_asks[{p}]={v}"
        if self.maker_bid is not None:
            o = self.maker_bid
            assert o.qty > 0 and o.q_ahead >= 0 and o.q_behind >= 0
            bg = self.bg_bids.get(o.price, 0)
            assert o.q_ahead + o.q_behind == bg, (
                f"Bid queue invariant broken: {o.q_ahead}+{o.q_behind} != {bg}"
            )
        if self.maker_ask is not None:
            o = self.maker_ask
            assert o.qty > 0 and o.q_ahead >= 0 and o.q_behind >= 0
            bg = self.bg_asks.get(o.price, 0)
            assert o.q_ahead + o.q_behind == bg, (
                f"Ask queue invariant broken: {o.q_ahead}+{o.q_behind} != {bg}"
            )

    # ------------------------------------------------------------------
    # Maker order operations
    # ------------------------------------------------------------------
    def cancel_maker(self, side: int) -> bool:
        """Cancel maker's resting order on ``side``. Returns True if an order was active."""
        if side == BID:
            if self.maker_bid is None:
                return False
            self.maker_bid = None
            self.cancel_count += 1
            return True
        if self.maker_ask is None:
            return False
        self.maker_ask = None
        self.cancel_count += 1
        return True

    def place_or_replace_maker(
        self,
        side: int,
        price: int | None,
        qty: int,
        time: float,
        *,
        force_replace: bool = False,
        post_only: bool = True,
        expected_order_id: int | None = None,
        strict_order_id: bool = False,
        order_id_override: int | None = None,
    ) -> list[FillEvent]:
        """Place, keep, cancel, or cancel/replace the maker's quote on ``side``.

        - When ``strict_order_id=True``, enforces exchange order-ID matching: a NEW order
          (``expected_order_id is None``) executes only when no order is resting, and a
          REPLACE/CANCEL (``expected_order_id is not None``) executes only when the live
          resting order still has that exact ``order_id`` (otherwise rejects silently as
          "Too Late to Cancel / Order Already Filled").
        - If ``price is None`` or ``qty <= 0``, cancels the existing quote on ``side``.
        - If an existing quote is already at the requested ``(price, qty)`` (checked BEFORE
          display-price sliding) and ``not force_replace``, keeps the quote untouched and
          preserves its exact ``q_ahead`` / ``q_behind``.
        - Otherwise cancels the old order and inserts the new order at the **back** of the
          queue at ``price`` (``q_ahead = bg_qty(price), q_behind = 0``).
        - If ``post_only=True`` and ``price`` would cross the opposite best quote, slides
          ``price`` to remain strictly passive (1 tick inside the opposite best) and resets
          queue priority to the back of that slid level.
        - If ``post_only=False`` and ``price`` crosses, executes immediately as a taker in
          strict FIFO order with Self-Trade Prevention (Cancel-Resting) against own quotes.
        """
        existing = self.maker_bid if side == BID else self.maker_ask

        if strict_order_id:
            if expected_order_id is None:
                if existing is not None:
                    return []
            elif existing is None or existing.order_id != expected_order_id:
                return []

        if price is None or qty <= 0:
            self.cancel_maker(side)
            return []

        # Preserve queue priority ONLY when the requested (pre-slide) target is unchanged.
        # A stale aggressive replace that gets display-price slid back to existing.price
        # still executes a cancel/replace and loses queue priority (real exchange behavior).
        if (
            existing is not None
            and not force_replace
            and existing.price == price
            and existing.qty == qty
        ):
            if order_id_override is not None:
                existing.order_id = order_id_override
            return []

        if post_only:
            if side == BID:
                ba = self.best_ask
                if price >= ba:
                    price = ba - 1
            else:
                bb = self.best_bid
                if price <= bb:
                    price = bb + 1

        if existing is not None:
            self.cancel_replace_count += 1
            if existing.price == price:
                self.queue_resets_same_price += 1
            if side == BID:
                self.maker_bid = None
            else:
                self.maker_ask = None

        fills: list[FillEvent] = []
        rem_qty = int(qty)

        # Handle immediate crossing when post_only=False (with strict FIFO & STP cancel-resting)
        if not post_only:
            if side == BID:
                while rem_qty > 0:
                    has_bg = bool(self.bg_asks)
                    has_m = self.maker_ask is not None
                    if not has_bg and not has_m:
                        break
                    if has_bg and has_m:
                        bg_best = min(self.bg_asks)
                        ba = bg_best if bg_best < self.maker_ask.price else self.maker_ask.price
                    elif has_bg:
                        ba = min(self.bg_asks)
                    else:
                        ba = self.maker_ask.price  # type: ignore[union-attr]
                    if price < ba:
                        break

                    if self.maker_ask is not None and self.maker_ask.price == ba:
                        m = self.maker_ask
                        if m.q_ahead > 0:
                            mid_b = self.mid_ticks
                            exec_q = min(rem_qty, m.q_ahead)
                            m.q_ahead -= exec_q
                            self._dec_bg(self.bg_asks, ba, exec_q)
                            rem_qty -= exec_q
                            fills.append(
                                FillEvent(
                                    time=time,
                                    side=BID,
                                    price_tick=ba,
                                    price=ba * self.tick_size,
                                    qty=exec_q,
                                    mid_before_ticks=mid_b,
                                    mid_before=mid_b * self.tick_size,
                                    is_maker=False,
                                    fee=exec_q * self.taker_fee,
                                )
                            )
                        if rem_qty > 0 and m.q_ahead == 0:
                            # Self-Trade Prevention (Cancel-Resting) before matching behind
                            self.cancel_maker(ASK)
                        if rem_qty > 0 and ba in self.bg_asks:
                            mid_b = self.mid_ticks
                            avail = self.bg_asks[ba]
                            exec_q = min(rem_qty, avail)
                            self._dec_bg(self.bg_asks, ba, exec_q)
                            rem_qty -= exec_q
                            fills.append(
                                FillEvent(
                                    time=time,
                                    side=BID,
                                    price_tick=ba,
                                    price=ba * self.tick_size,
                                    qty=exec_q,
                                    mid_before_ticks=mid_b,
                                    mid_before=mid_b * self.tick_size,
                                    is_maker=False,
                                    fee=exec_q * self.taker_fee,
                                )
                            )
                    else:
                        mid_b = self.mid_ticks
                        avail = self.bg_asks[ba]
                        exec_q = min(rem_qty, avail)
                        self._dec_bg(self.bg_asks, ba, exec_q)
                        rem_qty -= exec_q
                        fills.append(
                            FillEvent(
                                time=time,
                                side=BID,
                                price_tick=ba,
                                price=ba * self.tick_size,
                                qty=exec_q,
                                mid_before_ticks=mid_b,
                                mid_before=mid_b * self.tick_size,
                                is_maker=False,
                                fee=exec_q * self.taker_fee,
                            )
                        )
                self._ensure_side_liquidity(ASK, price + 1)
            else:
                while rem_qty > 0:
                    has_bg = bool(self.bg_bids)
                    has_m = self.maker_bid is not None
                    if not has_bg and not has_m:
                        break
                    if has_bg and has_m:
                        bg_best = max(self.bg_bids)
                        bb = bg_best if bg_best > self.maker_bid.price else self.maker_bid.price
                    elif has_bg:
                        bb = max(self.bg_bids)
                    else:
                        bb = self.maker_bid.price  # type: ignore[union-attr]
                    if price > bb:
                        break

                    if self.maker_bid is not None and self.maker_bid.price == bb:
                        m = self.maker_bid
                        if m.q_ahead > 0:
                            mid_b = self.mid_ticks
                            exec_q = min(rem_qty, m.q_ahead)
                            m.q_ahead -= exec_q
                            self._dec_bg(self.bg_bids, bb, exec_q)
                            rem_qty -= exec_q
                            fills.append(
                                FillEvent(
                                    time=time,
                                    side=ASK,
                                    price_tick=bb,
                                    price=bb * self.tick_size,
                                    qty=exec_q,
                                    mid_before_ticks=mid_b,
                                    mid_before=mid_b * self.tick_size,
                                    is_maker=False,
                                    fee=exec_q * self.taker_fee,
                                )
                            )
                        if rem_qty > 0 and m.q_ahead == 0:
                            # Self-Trade Prevention (Cancel-Resting) before matching behind
                            self.cancel_maker(BID)
                        if rem_qty > 0 and bb in self.bg_bids:
                            mid_b = self.mid_ticks
                            avail = self.bg_bids[bb]
                            exec_q = min(rem_qty, avail)
                            self._dec_bg(self.bg_bids, bb, exec_q)
                            rem_qty -= exec_q
                            fills.append(
                                FillEvent(
                                    time=time,
                                    side=ASK,
                                    price_tick=bb,
                                    price=bb * self.tick_size,
                                    qty=exec_q,
                                    mid_before_ticks=mid_b,
                                    mid_before=mid_b * self.tick_size,
                                    is_maker=False,
                                    fee=exec_q * self.taker_fee,
                                )
                            )
                    else:
                        mid_b = self.mid_ticks
                        avail = self.bg_bids[bb]
                        exec_q = min(rem_qty, avail)
                        self._dec_bg(self.bg_bids, bb, exec_q)
                        rem_qty -= exec_q
                        fills.append(
                            FillEvent(
                                time=time,
                                side=ASK,
                                price_tick=bb,
                                price=bb * self.tick_size,
                                qty=exec_q,
                                mid_before_ticks=mid_b,
                                mid_before=mid_b * self.tick_size,
                                is_maker=False,
                                fee=exec_q * self.taker_fee,
                            )
                        )
                self._ensure_side_liquidity(BID, price - 1)

        if rem_qty > 0:
            bg_book = self.bg_bids if side == BID else self.bg_asks
            q_ahead = bg_book.get(price, 0)
            if order_id_override is not None:
                oid = order_id_override
                if oid >= self._next_order_id:
                    self._next_order_id = oid + 1
            else:
                oid = self._next_order_id
                self._next_order_id += 1
            order = RestingOrder(
                order_id=oid,
                side=side,
                price=price,
                qty=rem_qty,
                q_ahead=q_ahead,
                q_behind=0,
                placed_time=time,
                initial_q_ahead=q_ahead,
                initial_level_depth=q_ahead + rem_qty,
            )
            if side == BID:
                self.maker_bid = order
            else:
                self.maker_ask = order

        return fills

    # ------------------------------------------------------------------
    # Background LP & aggressive market order operations
    # ------------------------------------------------------------------
    def add_background_limit(self, side: int, price: int, qty: int) -> bool:
        """Add background LP passive volume at the back of the queue at ``(side, price)``."""
        if qty <= 0:
            return False
        if side == BID:
            if price >= self.best_ask:
                return False
            self.bg_bids[price] = self.bg_bids.get(price, 0) + qty
            if self.maker_bid is not None and self.maker_bid.price == price:
                self.maker_bid.q_behind += qty
            return True
        if price <= self.best_bid:
            return False
        self.bg_asks[price] = self.bg_asks.get(price, 0) + qty
        if self.maker_ask is not None and self.maker_ask.price == price:
            self.maker_ask.q_behind += qty
        return True

    def cancel_background_limit(
        self,
        side: int,
        price: int,
        qty: int,
        rng: random.Random,
        *,
        front_bias: float = 0.0,
    ) -> int:
        """Cancel up to ``qty`` units of background volume at ``(side, price)``.

        When a maker rests at ``price``, cancelled units are split across ``q_ahead`` and
        ``q_behind`` proportionally (with optional ``front_bias`` during fast stale-quote pulls).
        """
        if qty <= 0:
            return 0
        bg_book = self.bg_bids if side == BID else self.bg_asks
        bg = bg_book.get(price, 0)
        if bg <= 0:
            return 0
        cancel_qty = min(qty, bg)

        maker = self.maker_bid if side == BID else self.maker_ask
        if maker is not None and maker.price == price:
            c_ahead = _sample_cancel_ahead(
                maker.q_ahead,
                maker.q_behind,
                cancel_qty,
                rng,
                front_bias=front_bias,
            )
            c_behind = cancel_qty - c_ahead
            maker.q_ahead -= c_ahead
            maker.q_behind -= c_behind

        new_bg = bg - cancel_qty
        if new_bg == 0:
            del bg_book[price]
        else:
            bg_book[price] = new_bg
        return cancel_qty

    def execute_market_order(
        self,
        aggressor_side: int,
        qty: int,
        time: float,
        *,
        is_toxic_sweep: bool = False,
        in_hawkes_burst: bool = False,
        obi_before_trade: float = 0.0,
    ) -> list[FillEvent]:
        """Execute an aggressive market order strictly in FIFO price-time priority.

        ``aggressor_side == BID (+1)`` is an aggressive BUY lifting the ASK book
        (resulting in SELL ``-1`` fills for a resting maker ask).
        ``aggressor_side == ASK (-1)`` is an aggressive SELL hitting the BID book
        (resulting in BUY ``+1`` fills for a resting maker bid).
        """
        if qty <= 0:
            return []

        mid_before_ticks = self.mid_ticks
        mid_before = mid_before_ticks * self.tick_size
        fills: list[FillEvent] = []
        qty_rem = int(qty)

        if aggressor_side == BID:
            # Aggressive buy lifts asks in ascending price order
            last_swept_p = int(math.floor(mid_before_ticks)) + 1
            while qty_rem > 0:
                has_bg = bool(self.bg_asks)
                has_m = self.maker_ask is not None
                if not has_bg and not has_m:
                    break
                if has_bg and has_m:
                    bg_best = min(self.bg_asks)
                    p = bg_best if bg_best < self.maker_ask.price else self.maker_ask.price
                elif has_bg:
                    p = min(self.bg_asks)
                else:
                    p = self.maker_ask.price  # type: ignore[union-attr]
                last_swept_p = p

                if self.maker_ask is not None and self.maker_ask.price == p:
                    m = self.maker_ask
                    q_ahead_before = m.q_ahead
                    q_behind_now = m.q_behind
                    if m.q_ahead > 0:
                        hit_a = min(qty_rem, m.q_ahead)
                        m.q_ahead -= hit_a
                        self._dec_bg(self.bg_asks, p, hit_a)
                        qty_rem -= hit_a
                    if qty_rem > 0 and m.q_ahead == 0:
                        hit_m = min(qty_rem, m.qty)
                        m.qty -= hit_m
                        qty_rem -= hit_m
                        fills.append(
                            FillEvent(
                                time=time,
                                side=ASK,  # maker sold
                                price_tick=p,
                                price=p * self.tick_size,
                                qty=hit_m,
                                mid_before_ticks=mid_before_ticks,
                                mid_before=mid_before,
                                is_maker=True,
                                fee=hit_m * self.maker_fee,
                                is_toxic_sweep=is_toxic_sweep,
                                q_ahead_at_place=m.initial_q_ahead,
                                level_depth_at_place=m.initial_level_depth,
                                q_ahead_before_trade=q_ahead_before,
                                q_behind_at_fill=q_behind_now,
                                quote_age_s=max(0.0, time - m.placed_time),
                                in_hawkes_burst=in_hawkes_burst,
                                obi_before_trade=obi_before_trade,
                            )
                        )
                        if m.qty == 0:
                            self.maker_ask = None
                    if qty_rem > 0 and p in self.bg_asks:
                        hit_b = min(qty_rem, self.bg_asks[p])
                        self._dec_bg(self.bg_asks, p, hit_b)
                        qty_rem -= hit_b
                else:
                    hit_bg = min(qty_rem, self.bg_asks[p])
                    self._dec_bg(self.bg_asks, p, hit_bg)
                    qty_rem -= hit_bg

            self._ensure_side_liquidity(ASK, last_swept_p + 1)
        else:
            # Aggressive sell hits bids in descending price order
            last_swept_p = int(math.ceil(mid_before_ticks)) - 1
            while qty_rem > 0:
                has_bg = bool(self.bg_bids)
                has_m = self.maker_bid is not None
                if not has_bg and not has_m:
                    break
                if has_bg and has_m:
                    bg_best = max(self.bg_bids)
                    p = bg_best if bg_best > self.maker_bid.price else self.maker_bid.price
                elif has_bg:
                    p = max(self.bg_bids)
                else:
                    p = self.maker_bid.price  # type: ignore[union-attr]
                last_swept_p = p

                if self.maker_bid is not None and self.maker_bid.price == p:
                    m = self.maker_bid
                    q_ahead_before = m.q_ahead
                    q_behind_now = m.q_behind
                    if m.q_ahead > 0:
                        hit_a = min(qty_rem, m.q_ahead)
                        m.q_ahead -= hit_a
                        self._dec_bg(self.bg_bids, p, hit_a)
                        qty_rem -= hit_a
                    if qty_rem > 0 and m.q_ahead == 0:
                        hit_m = min(qty_rem, m.qty)
                        m.qty -= hit_m
                        qty_rem -= hit_m
                        fills.append(
                            FillEvent(
                                time=time,
                                side=BID,  # maker bought
                                price_tick=p,
                                price=p * self.tick_size,
                                qty=hit_m,
                                mid_before_ticks=mid_before_ticks,
                                mid_before=mid_before,
                                is_maker=True,
                                fee=hit_m * self.maker_fee,
                                is_toxic_sweep=is_toxic_sweep,
                                q_ahead_at_place=m.initial_q_ahead,
                                level_depth_at_place=m.initial_level_depth,
                                q_ahead_before_trade=q_ahead_before,
                                q_behind_at_fill=q_behind_now,
                                quote_age_s=max(0.0, time - m.placed_time),
                                in_hawkes_burst=in_hawkes_burst,
                                obi_before_trade=obi_before_trade,
                            )
                        )
                        if m.qty == 0:
                            self.maker_bid = None
                    if qty_rem > 0 and p in self.bg_bids:
                        hit_b = min(qty_rem, self.bg_bids[p])
                        self._dec_bg(self.bg_bids, p, hit_b)
                        qty_rem -= hit_b
                else:
                    hit_bg = min(qty_rem, self.bg_bids[p])
                    self._dec_bg(self.bg_bids, p, hit_bg)
                    qty_rem -= hit_bg

            self._ensure_side_liquidity(BID, last_swept_p - 1)

        return fills

    def replenish_around_fair(
        self,
        fair_ticks: float,
        rng: random.Random,
        *,
        stale_pull_frac: float = 0.0,
        front_bias: float = 0.0,
        cancel_rng: random.Random | None = None,
    ) -> None:
        """Background LP book maintenance around latent fair value ``fair_ticks``.

        - Cancels a fraction of stale background quotes (bids > fair - 0.5, asks < fair + 0.5).
        - Replenishes depth across ``num_levels`` ticks on each side so the book tracks fair value.
        - Prunes far-away background levels to keep the book compact and fast.
        """
        c_rng = rng if cancel_rng is None else cancel_rng
        nearest_tick = int(round(fair_ticks))
        if abs(fair_ticks - nearest_tick) < 0.10:
            # Allow transient 2-tick spread when fair sits right on an integer tick
            target_bid = nearest_tick - 1
            target_ask = nearest_tick + 1
        else:
            # Default 1-tick spread bracketing latent fair value
            target_bid = int(math.floor(fair_ticks))
            target_ask = target_bid + 1

        # 1. Pull stale background quotes
        if stale_pull_frac > 0.0:
            stale_bids = [p for p in self.bg_bids if p > target_bid]
            for p in stale_bids:
                q_cancel = max(1, int(round(self.bg_bids[p] * stale_pull_frac)))
                self.cancel_background_limit(BID, p, q_cancel, c_rng, front_bias=front_bias)
            stale_asks = [p for p in self.bg_asks if p < target_ask]
            for p in stale_asks:
                q_cancel = max(1, int(round(self.bg_asks[p] * stale_pull_frac)))
                self.cancel_background_limit(ASK, p, q_cancel, c_rng, front_bias=front_bias)

        # 2. Keep multi-level background depth populated around [target_bid, target_ask]
        ba = self.best_ask
        for lvl in range(self.num_levels):
            p = target_bid - lvl
            if p >= ba:
                continue
            desired = self.base_depth + 2 * lvl
            cur = self.bg_bids.get(p, 0)
            if cur < desired - 2:
                add_q = rng.randint(2, max(2, desired - cur))
                self.add_background_limit(BID, p, add_q)

        bb = self.best_bid
        for lvl in range(self.num_levels):
            p = target_ask + lvl
            if p <= bb:
                continue
            desired = self.base_depth + 2 * lvl
            cur = self.bg_asks.get(p, 0)
            if cur < desired - 2:
                add_q = rng.randint(2, max(2, desired - cur))
                self.add_background_limit(ASK, p, add_q)

        # 3. Prune deep background levels beyond num_levels + 4 ticks (never deleting maker level)
        min_keep_bid = target_bid - self.num_levels - 4
        for p in list(self.bg_bids):
            if p < min_keep_bid and (self.maker_bid is None or self.maker_bid.price != p):
                del self.bg_bids[p]
        max_keep_ask = target_ask + self.num_levels + 4
        for p in list(self.bg_asks):
            if p > max_keep_ask and (self.maker_ask is None or self.maker_ask.price != p):
                del self.bg_asks[p]

        self._ensure_side_liquidity(BID, target_bid)
        self._ensure_side_liquidity(ASK, target_ask)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _dec_bg(book: dict[int, int], price: int, amount: int) -> None:
        rem = book[price] - amount
        if rem <= 0:
            del book[price]
        else:
            book[price] = rem

    def _ensure_side_liquidity(self, side: int, anchor_tick: int) -> None:
        if side == BID and not self.bg_bids and self.maker_bid is None:
            safe_p = min(anchor_tick, self.best_ask - 1) if (self.bg_asks or self.maker_ask) else anchor_tick
            self.bg_bids[safe_p] = self.base_depth
        elif side == ASK and not self.bg_asks and self.maker_ask is None:
            safe_p = max(anchor_tick, self.best_bid + 1) if (self.bg_bids or self.maker_bid) else anchor_tick
            self.bg_asks[safe_p] = self.base_depth
