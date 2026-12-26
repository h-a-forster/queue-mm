"""Tests for integer-tick FIFO Price-Time Priority LOB and exact queue-ahead/behind tracking."""

from __future__ import annotations

import random

from queue_mm.lob import ASK, BID, IntegerTickLOB


def test_fifo_queue_placement_and_back_of_queue_penalty() -> None:
    lob = IntegerTickLOB(initial_mid_tick=10_000, base_depth=10)
    lob.assert_invariants()

    # Initial best bid = 10_000 with bg depth 10
    assert lob.best_bid == 10_000
    assert lob.best_ask == 10_001
    assert lob.bg_bids[10_000] == 10

    # Place maker bid at 10_000 -> starts strictly at back of queue (q_ahead=10, q_behind=0)
    fills = lob.place_or_replace_maker(BID, 10_000, 2, time=0.0)
    assert fills == []
    assert lob.maker_bid is not None
    assert lob.maker_bid.q_ahead == 10
    assert lob.maker_bid.q_behind == 0
    lob.assert_invariants()

    # Background LP joins at 10_000 -> goes strictly BEHIND our maker order
    lob.add_background_limit(BID, 10_000, 7)
    assert lob.maker_bid.q_ahead == 10
    assert lob.maker_bid.q_behind == 7
    lob.assert_invariants()

    # Aggressive sell of 6 hits strictly q_ahead (maker NOT filled yet!)
    fills = lob.execute_market_order(ASK, 6, time=1.0)
    assert fills == []
    assert lob.maker_bid.q_ahead == 4
    assert lob.maker_bid.q_behind == 7
    lob.assert_invariants()

    # Keeping the same order preserves priority
    lob.place_or_replace_maker(BID, 10_000, 2, time=1.5, force_replace=False)
    assert lob.maker_bid.q_ahead == 4
    assert lob.maker_bid.q_behind == 7
    assert lob.queue_resets_same_price == 0

    # Cancelling and re-quoting at the EXACT SAME PRICE sends maker to the back of the queue!
    lob.place_or_replace_maker(BID, 10_000, 2, time=2.0, force_replace=True)
    assert lob.maker_bid.q_ahead == 11  # 4 + 7 background volume now all ahead!
    assert lob.maker_bid.q_behind == 0
    assert lob.queue_resets_same_price == 1
    lob.assert_invariants()


def test_fifo_execution_order_ahead_maker_behind() -> None:
    lob = IntegerTickLOB(initial_mid_tick=10_000, base_depth=5)
    lob.place_or_replace_maker(ASK, 10_001, 3, time=0.0)
    lob.add_background_limit(ASK, 10_001, 6)
    assert lob.maker_ask is not None
    assert (lob.maker_ask.q_ahead, lob.maker_ask.qty, lob.maker_ask.q_behind) == (5, 3, 6)

    # Aggressive buy of 7 consumes 5 ahead + 2 of maker's 3 (leaving 1 maker, 6 behind)
    fills = lob.execute_market_order(BID, 7, time=1.0)
    assert len(fills) == 1
    assert fills[0].side == ASK  # maker sold
    assert fills[0].qty == 2
    assert fills[0].price_tick == 10_001
    assert fills[0].is_maker is True
    assert lob.maker_ask is not None
    assert (lob.maker_ask.q_ahead, lob.maker_ask.qty, lob.maker_ask.q_behind) == (0, 1, 6)
    lob.assert_invariants()

    # Aggressive buy of 4 consumes remaining 1 maker + 3 behind (leaving 3 background)
    fills2 = lob.execute_market_order(BID, 4, time=2.0)
    assert len(fills2) == 1
    assert fills2[0].qty == 1
    assert lob.maker_ask is None
    assert lob.bg_asks[10_001] == 3
    lob.assert_invariants()


def test_background_cancellation_preserves_queue_invariant() -> None:
    lob = IntegerTickLOB(initial_mid_tick=10_000, base_depth=20)
    lob.place_or_replace_maker(BID, 10_000, 1, time=0.0)
    lob.add_background_limit(BID, 10_000, 15)
    rng = random.Random(42)

    for _ in range(25):
        if lob.bg_bids.get(10_000, 0) == 0:
            break
        lob.cancel_background_limit(BID, 10_000, 2, rng, front_bias=0.25)
        lob.assert_invariants()

    assert lob.maker_bid is not None
    assert lob.maker_bid.q_ahead + lob.maker_bid.q_behind == lob.bg_bids.get(10_000, 0)


def test_crossing_order_executes_as_taker_when_not_post_only() -> None:
    lob = IntegerTickLOB(initial_mid_tick=10_000, base_depth=5, taker_fee=0.003)
    fills = lob.place_or_replace_maker(BID, 10_001, 2, time=0.5, post_only=False)
    assert len(fills) == 1
    assert fills[0].side == BID
    assert fills[0].price_tick == 10_001
    assert fills[0].qty == 2
    assert fills[0].is_maker is False
    assert fills[0].fee == 2 * 0.003
    assert lob.maker_bid is None
    assert lob.bg_asks[10_001] == 3
    lob.assert_invariants()


def test_obi_and_microprice_exact() -> None:
    lob = IntegerTickLOB(initial_mid_tick=10_000, base_depth=10)
    # Add 20 to bid -> qb=30, qa=10, obi = (30-10)/40 = +0.5
    lob.add_background_limit(BID, 10_000, 20)
    obi, micro = lob.obi_and_microprice()
    assert abs(obi - 0.5) < 1e-12
    # micro = (10000*10 + 10001*30) / 40 = 10000.75
    assert abs(micro - 10_000.75) < 1e-12


def test_replenish_around_fair_maintains_one_tick_spread_off_integers() -> None:
    """Off-integer fair values must bracket a 1-tick spread, widening to 2 ticks only near integers."""
    rng = random.Random(123)
    for fair in (10_000.25, 10_000.35, 10_000.50, 10_000.75):
        lob = IntegerTickLOB(initial_mid_tick=10_000, base_depth=14)
        lob.bg_bids.clear()
        lob.bg_asks.clear()
        lob.replenish_around_fair(fair, rng)
        lob.assert_invariants()
        assert lob.spread_ticks == 1, f"Expected 1-tick spread for fair={fair}, got {lob.spread_ticks}"
        assert lob.best_bid <= fair <= lob.best_ask

    # Right on an integer tick, a transient 2-tick bracket [tick-1, tick+1] is allowed
    lob_int = IntegerTickLOB(initial_mid_tick=10_000, base_depth=14)
    lob_int.bg_bids.clear()
    lob_int.bg_asks.clear()
    lob_int.replenish_around_fair(10_000.0, rng)
    lob_int.assert_invariants()
    assert lob_int.best_bid == 9_999
    assert lob_int.best_ask == 10_001
    assert lob_int.spread_ticks == 2


def test_cancel_background_limit_exact_hypergeometric_unbiased() -> None:
    """Uniform background cancels (front_bias=0) must be exact Hypergeometric (unbiased E[c_ahead])."""
    rng = random.Random(2026)
    n_trials = 4000
    ahead_cancelled = 0
    for _ in range(n_trials):
        lob = IntegerTickLOB(initial_mid_tick=10_000, base_depth=1)
        lob.place_or_replace_maker(BID, 10_000, 1, time=0.0)
        lob.add_background_limit(BID, 10_000, 4)
        # q_ahead=1, q_behind=4, bg=5; cancelling 4 units without replacement -> P(c_ahead=1) = 4/5 = 0.8
        lob.cancel_background_limit(BID, 10_000, 4, rng, front_bias=0.0)
        assert lob.maker_bid is not None
        ahead_cancelled += 1 - lob.maker_bid.q_ahead
        lob.assert_invariants()

    emp_mean = ahead_cancelled / n_trials
    # True Hypergeometric mean = 0.80, SE = sqrt(0.8*0.2/4000) = 0.00632 -> 4 SE = 0.0253
    assert abs(emp_mean - 0.80) < 0.03, f"Expected unbiased Hypergeometric mean 0.80, got {emp_mean:.4f}"


def test_execute_market_order_full_wipeout_anchors_beyond_swept_price() -> None:
    """Wiping out an entire book side must replenish beyond the last swept price, never backwards."""
    lob = IntegerTickLOB(initial_mid_tick=10_000, num_levels=3, base_depth=5)
    # Asks at 10001 (5), 10002 (7), 10003 (9) -> total 21 lots
    fills = lob.execute_market_order(BID, 25, time=1.0)
    assert fills == []
    lob.assert_invariants()
    assert lob.best_ask >= 10_004, f"Replenished ask moved backwards to {lob.best_ask}"

    lob2 = IntegerTickLOB(initial_mid_tick=10_000, num_levels=3, base_depth=5)
    # Bids at 10000 (5), 9999 (7), 9998 (9) -> total 21 lots
    fills2 = lob2.execute_market_order(ASK, 25, time=1.0)
    assert fills2 == []
    lob2.assert_invariants()
    assert lob2.best_bid <= 9_997, f"Replenished bid moved backwards to {lob2.best_bid}"


def test_multi_level_sweep_hits_deep_maker_in_strict_fifo_order() -> None:
    """Multi-level sweep clears touch completely before reaching a deeper resting maker."""
    lob = IntegerTickLOB(initial_mid_tick=10_000, num_levels=4, base_depth=5)
    # Touch ask 10001 has 5; level 2 ask 10002 has 7. Place maker ask of qty 3 at 10002.
    lob.place_or_replace_maker(ASK, 10_002, 3, time=0.0)
    lob.add_background_limit(ASK, 10_002, 4)
    assert lob.maker_ask is not None
    assert (lob.maker_ask.q_ahead, lob.maker_ask.qty, lob.maker_ask.q_behind) == (7, 3, 4)

    # Sweep 14 lots: 5 @ 10001 + 7 ahead @ 10002 + 2 of maker's 3 @ 10002
    fills = lob.execute_market_order(BID, 14, time=1.0)
    assert len(fills) == 1
    assert fills[0].price_tick == 10_002
    assert fills[0].qty == 2
    assert lob.maker_ask is not None
    assert (lob.maker_ask.q_ahead, lob.maker_ask.qty, lob.maker_ask.q_behind) == (0, 1, 4)
    lob.assert_invariants()


def test_post_only_false_preserves_opposite_maker_queue_and_prevents_self_trade() -> None:
    """Crossing with post_only=False must preserve opposite-maker FIFO invariants and prevent self-trade."""
    # Case 1: crossing qty consumes strictly from q_ahead ahead of own resting ask
    lob = IntegerTickLOB(initial_mid_tick=10_000, base_depth=10)
    lob.place_or_replace_maker(ASK, 10_001, 2, time=0.0)
    lob.add_background_limit(ASK, 10_001, 5)
    fills = lob.place_or_replace_maker(BID, 10_001, 3, time=1.0, post_only=False)
    assert len(fills) == 1 and fills[0].qty == 3 and fills[0].is_maker is False
    assert lob.maker_ask is not None
    assert (lob.maker_ask.q_ahead, lob.maker_ask.q_behind) == (7, 5)
    lob.assert_invariants()

    # Case 2: crossing reaches own resting ask -> STP cancels resting ask, no crossed book
    lob2 = IntegerTickLOB(initial_mid_tick=10_000, base_depth=10)
    lob2.bg_bids = {9_999: 10}
    lob2.place_or_replace_maker(ASK, 10_000, 2, time=0.0)
    fills2 = lob2.place_or_replace_maker(BID, 10_000, 1, time=1.0, post_only=False)
    assert fills2 == []
    assert lob2.maker_ask is None
    assert lob2.maker_bid is not None and lob2.maker_bid.price == 10_000
    lob2.assert_invariants()


def test_post_only_display_price_slide_resets_queue_priority() -> None:
    """A stale aggressive replace slid back to existing.price must execute a cancel/replace and lose priority."""
    lob = IntegerTickLOB(initial_mid_tick=10_000, base_depth=5)
    lob.bg_bids[10_000] = 5
    lob.place_or_replace_maker(BID, 10_000, 1, time=0.0)
    # Move maker to front of queue by adding behind and trading ahead
    lob.add_background_limit(BID, 10_000, 5)
    lob.execute_market_order(ASK, 5, time=0.5)
    assert lob.maker_bid is not None
    assert (lob.maker_bid.q_ahead, lob.maker_bid.q_behind) == (0, 5)

    # Stale in-flight replace to 10_001 (== best_ask) slides back to 10_000 -> must reset to back!
    lob.place_or_replace_maker(BID, 10_001, 1, time=1.0, post_only=True)
    assert lob.maker_bid is not None
    assert (lob.maker_bid.q_ahead, lob.maker_bid.q_behind) == (5, 0)
    assert lob.cancel_replace_count == 1
    assert lob.queue_resets_same_price == 1
    lob.assert_invariants()


def test_strict_order_id_rejects_stale_replace_on_filled_order() -> None:
    """With strict_order_id=True, a replace referencing an already-filled order must be rejected."""
    lob = IntegerTickLOB(initial_mid_tick=10_000, base_depth=2)
    lob.place_or_replace_maker(
        BID, 10_000, 1, time=0.0, strict_order_id=True, expected_order_id=None, order_id_override=7
    )
    assert lob.maker_bid is not None and lob.maker_bid.order_id == 7

    # Fill the resting order completely
    fills = lob.execute_market_order(ASK, 3, time=0.5)
    assert len(fills) == 1 and lob.maker_bid is None

    # Stale replace targeting order_id=7 must be rejected (no resurrection)
    lob.place_or_replace_maker(
        BID, 9_999, 1, time=0.6, strict_order_id=True, expected_order_id=7, order_id_override=8
    )
    assert lob.maker_bid is None
    lob.assert_invariants()


def test_lob_validation_and_cancel_ahead_clamping() -> None:
    """Invalid LOB parameters raise ValueError and _sample_cancel_ahead clamps out-of-range inputs."""
    import pytest

    from queue_mm.lob import _sample_cancel_ahead

    with pytest.raises(ValueError, match="tick_size"):
        IntegerTickLOB(tick_size=0.0)
    with pytest.raises(ValueError, match="num_levels"):
        IntegerTickLOB(num_levels=0)
    with pytest.raises(ValueError, match="base_depth"):
        IntegerTickLOB(base_depth=0)

    rng = random.Random(7)
    assert _sample_cancel_ahead(3, 2, 10, rng, front_bias=-0.5) == 3

