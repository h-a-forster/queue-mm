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
