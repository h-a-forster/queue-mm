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
