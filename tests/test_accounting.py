"""Exact P&L and markout conservation law tests (< 1e-12 across all horizons and policies)."""

from __future__ import annotations

import pytest

from queue_mm.accounting import CANONICAL_HORIZONS, compute_path_attribution
from queue_mm.lob import ASK, BID, FillEvent
from queue_mm.policies import make_policy
from queue_mm.simulator import SimConfig, run_simulation


def test_exact_pnl_conservation_synthetic_fills() -> None:
    fills = [
        FillEvent(
            time=1.0,
            side=BID,
            price_tick=10_000,
            price=100.00,
            qty=2,
            mid_before_ticks=10_000.5,
            mid_before=100.005,
            is_maker=True,
            fee=-0.0010,
        ),
        FillEvent(
            time=3.5,
            side=ASK,
            price_tick=10_002,
            price=100.02,
            qty=1,
            mid_before_ticks=10_001.5,
            mid_before=100.015,
            is_maker=True,
            fee=-0.0005,
        ),
        FillEvent(
            time=12.0,
            side=BID,
            price_tick=9_999,
            price=99.99,
            qty=1,
            mid_before_ticks=9_998.5,
            mid_before=99.985,
            is_maker=False,
            fee=0.0030,
        ),
    ]
    mid_times = [0.0, 1.5, 4.0, 9.0, 15.0, 30.0]
    mid_prices = [100.005, 100.015, 100.025, 99.995, 99.985, 100.035]

    attr = compute_path_attribution(
        fills=fills,
        mid_times=mid_times,
        mid_prices=mid_prices,
        horizon_T=30.0,
        tick_size=0.01,
        inventory_std=1.0,
        max_abs_inventory=2,
        cancel_replace_count=3,
        queue_resets_same_price=1,
    )
    assert attr.max_conservation_error < 1e-12
    for tau in CANONICAL_HORIZONS:
        d = attr.decompositions[tau]
        assert d.conservation_error < 1e-12
        assert abs(
            (d.gross_spread + d.adverse_selection + d.inventory_drift_mtm + d.net_fees)
            - d.exact_total_pnl
        ) < 1e-12


@pytest.mark.parametrize(
    "policy_name",
    ["naive-fixed", "as-textbook", "obi-skew", "hawkes-toxic", "queue-aware-full"],
)
def test_conservation_and_lob_invariants_across_all_policies(policy_name: str) -> None:
    """Assert < 1e-12 P&L conservation and LOB invariants on every event for all 5 policies."""
    cfg = SimConfig(horizon_s=45.0, latency_ms=10.0)
    policy = make_policy(policy_name)
    for seed in range(5):
        attr = run_simulation(policy, cfg, seed=100 + seed, check_invariants=True)
        assert attr.max_conservation_error < 1e-12
        for tau in CANONICAL_HORIZONS:
            assert attr.decompositions[tau].conservation_error < 1e-12


def test_deterministic_reproducibility_same_seed() -> None:
    cfg = SimConfig(horizon_s=40.0, latency_ms=20.0)
    p1 = make_policy("queue-aware-full")
    p2 = make_policy("queue-aware-full")
    a1 = run_simulation(p1, cfg, seed=2026)
    a2 = run_simulation(p2, cfg, seed=2026)
    assert a1.exact_total_pnl == a2.exact_total_pnl
    assert a1.total_fills == a2.total_fills
    assert a1.gross_spread == a2.gross_spread
    assert a1.adverse_selection_5s == a2.adverse_selection_5s


def test_conservation_adversarial_edge_cases() -> None:
    """Zero fills, late fills past T-30s, mixed maker/taker fees, and mid history extending past T."""
    # 1. Zero fills
    attr_zero = compute_path_attribution(
        fills=[],
        mid_times=[0.0, 50.0, 100.0],
        mid_prices=[100.005, 100.255, 99.805],
        horizon_T=100.0,
        tick_size=0.01,
        inventory_std=0.0,
        max_abs_inventory=0,
        cancel_replace_count=0,
        queue_resets_same_price=0,
    )
    assert attr_zero.exact_total_pnl == 0.0
    assert attr_zero.max_conservation_error == 0.0
    assert attr_zero.final_inventory == 0
    assert attr_zero.total_volume == 0

    # 2. Fills right before session end (t + 30s > horizon_T), non-zero terminal inventory,
    #    both maker rebate & taker fee, AND mid_times extending past horizon_T.
    late_fills = [
        FillEvent(
            time=95.0,
            side=BID,
            price_tick=10_000,
            price=100.00,
            qty=3,
            mid_before_ticks=10_000.5,
            mid_before=100.005,
            is_maker=True,
            fee=-0.0015,
        ),
        FillEvent(
            time=99.5,
            side=ASK,
            price_tick=10_003,
            price=100.03,
            qty=1,
            mid_before_ticks=10_002.5,
            mid_before=100.025,
            is_maker=False,
            fee=0.0030,
        ),
    ]
    # Note: t=120.0 entry is BEYOND horizon_T=100.0; terminal_mid MUST be mid(100.0)=100.055, not 105.005!
    attr_late = compute_path_attribution(
        fills=late_fills,
        mid_times=[0.0, 95.0, 96.0, 99.5, 100.0, 120.0],
        mid_prices=[100.005, 100.005, 100.015, 100.025, 100.055, 105.005],
        horizon_T=100.0,
        tick_size=0.01,
        inventory_std=1.2,
        max_abs_inventory=3,
        cancel_replace_count=4,
        queue_resets_same_price=0,
    )
    assert attr_late.terminal_mid == pytest.approx(100.055)
    assert attr_late.final_inventory == 2
    assert attr_late.max_conservation_error < 1e-12
    # For the t=99.5 fill with tau=5s and tau=30s clamped to T=100.0, inventory_drift_mtm(30s) must be 0
    assert abs(attr_late.decompositions[30.0].inventory_drift_mtm) < 1e-12


def test_fill_queue_position_and_age_diagnostics_consistency() -> None:
    """Per-fill queue-position, age, and markout diagnostics must match path-level aggregates."""
    cfg = SimConfig(horizon_s=60.0, latency_ms=5.0)
    policy = make_policy("queue-aware-full")
    attr_fast = run_simulation(policy, cfg, seed=314, record_fill_details=False)
    attr_det = run_simulation(policy, cfg, seed=314, record_fill_details=True)

    # Recording fill diagnostics must never perturb simulation trajectory or P&L
    assert attr_fast.exact_total_pnl == attr_det.exact_total_pnl
    assert attr_fast.total_fills == attr_det.total_fills
    assert attr_fast.fill_diagnostics == ()
    assert len(attr_det.fill_diagnostics) == attr_det.total_fills > 0

    tot_qty = sum(fd.qty for fd in attr_det.fill_diagnostics)
    assert tot_qty == attr_det.total_volume
    for fd in attr_det.fill_diagnostics:
        assert fd.quote_age_s >= 0.0
        assert fd.q_ahead_at_place >= 0
        assert fd.q_ahead_before_trade >= 0
        assert 0.0 <= fd.initial_queue_quantile <= 1.0
        assert abs(fd.net_edge_5s_ticks - (fd.gross_spread_ticks + fd.markout_5s_ticks)) < 1e-12

    # Volume-weighted 5s markout from per-fill diagnostics must match PathAttribution curve
    w_mo5 = sum(fd.qty * fd.markout_5s_ticks for fd in attr_det.fill_diagnostics) / tot_qty
    assert abs(w_mo5 - attr_det.markout_curve_ticks[5.0]) < 1e-11


def test_fill_diagnostics_zero_post_fill_leakage_and_partial_fills() -> None:
    """Multi-lot partial fills and sweeps must record strictly pre-trade queue, mid, and OBI state."""
    from queue_mm.lob import IntegerTickLOB

    lob = IntegerTickLOB(initial_mid_tick=10_000, tick_size=0.01, base_depth=10)
    lob.place_or_replace_maker(ASK, 10_002, 3, time=1.0)
    mid_pre = lob.mid_ticks
    obi_pre, _ = lob.obi_and_microprice()

    # Sweep 10 lots at 10001 + 12 bg lots at 10002 + 1 lot of maker's 3-lot quote at 10002
    fills1 = lob.execute_market_order(
        BID, 23, time=2.5, is_toxic_sweep=True, in_hawkes_burst=True, obi_before_trade=obi_pre
    )
    assert len(fills1) == 1
    f1 = fills1[0]
    assert f1.qty == 1
    assert f1.mid_before_ticks == mid_pre
    assert f1.obi_before_trade == obi_pre
    assert f1.q_ahead_at_place == 12
    assert f1.level_depth_at_place == 15
    assert f1.q_ahead_before_trade == 12
    assert f1.q_behind_at_fill == 0
    assert f1.quote_age_s == pytest.approx(1.5)
    assert lob.maker_ask is not None and lob.maker_ask.qty == 2 and lob.maker_ask.q_ahead == 0

    # Follow-up trade fills remaining 2 lots from front of queue (q_ahead_before_trade == 0)
    obi_pre2, _ = lob.obi_and_microprice()
    fills2 = lob.execute_market_order(
        BID, 2, time=3.0, is_toxic_sweep=False, in_hawkes_burst=False, obi_before_trade=obi_pre2
    )
    assert len(fills2) == 1
    f2 = fills2[0]
    assert f2.qty == 2
    assert f2.q_ahead_before_trade == 0
    assert f2.q_ahead_at_place == 12
    assert f2.quote_age_s == pytest.approx(2.0)
    assert lob.maker_ask is None
    lob.assert_invariants()


def test_conservation_high_notional_non_dyadic_asset_prices_and_validation() -> None:
    """High non-dyadic asset prices ($10,000+) must not trip spurious ULP conservation failures."""
    cfg = SimConfig(horizon_s=40.0, initial_mid_tick=1_000_000, tick_size=0.01)
    attr = run_simulation(make_policy("naive-fixed"), cfg, seed=42)
    assert attr.total_fills > 0
    assert attr.max_conservation_error < 1e-10

    with pytest.raises(ValueError, match="tick_size"):
        compute_path_attribution(
            fills=[],
            mid_times=[0.0, 1.0],
            mid_prices=[100.0, 100.0],
            horizon_T=1.0,
            tick_size=0.0,
            inventory_std=0.0,
            max_abs_inventory=0,
            cancel_replace_count=0,
            queue_resets_same_price=0,
        )
    with pytest.raises(ValueError, match="non-decreasing"):
        compute_path_attribution(
            fills=[],
            mid_times=[0.0, 2.0, 1.0],
            mid_prices=[100.0, 100.0, 100.0],
            horizon_T=2.0,
            tick_size=0.01,
            inventory_std=0.0,
            max_abs_inventory=0,
            cancel_replace_count=0,
            queue_resets_same_price=0,
        )


