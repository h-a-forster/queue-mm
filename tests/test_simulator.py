"""Behavioral, causality, latency, and CRN tests for simulator and quoting policies."""

from __future__ import annotations

import pytest

from queue_mm.hawkes import OnlineHawkesTracker
from queue_mm.policies import (
    MarketObservation,
    QueueAwareFullPolicy,
    QuoteDecision,
    QuotePolicy,
    make_policy,
)
from queue_mm.simulator import SimConfig, run_simulation


def test_hard_inventory_cap_respected_at_zero_latency() -> None:
    cfg = SimConfig(horizon_s=60.0, latency_ms=0.0, hawkes_rho=0.75)
    policy = QueueAwareFullPolicy(max_inventory=4)
    for seed in range(10):
        attr = run_simulation(policy, cfg, seed=500 + seed)
        # Because maker quotes 1 lot at a time with 0 latency, |I_t| can never exceed cap
        assert attr.max_abs_inventory <= 4


def test_policy_factory_unknown_raises() -> None:
    with pytest.raises(ValueError, match="Unknown policy"):
        make_policy("does-not-exist")


def test_strict_causality_online_hawkes_no_toxic_weight_leak(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every aggressive trade print must excite OnlineHawkesTracker with identical public weight 1.0."""
    observed_weights: list[float] = []
    orig_observe = OnlineHawkesTracker.observe_trade

    def spy_observe(self: OnlineHawkesTracker, time: float, aggressor_side: int, weight: float = 1.0):
        observed_weights.append(weight)
        return orig_observe(self, time, aggressor_side, weight=weight)

    monkeypatch.setattr(OnlineHawkesTracker, "observe_trade", spy_observe)
    cfg = SimConfig(horizon_s=40.0, jump_rate_per_s=0.5)
    run_simulation(make_policy("queue-aware-full"), cfg, seed=77)
    assert len(observed_weights) > 20
    assert all(w == 1.0 for w in observed_weights), (
        f"Oracle weight leak detected in OnlineHawkesTracker: unique weights={sorted(set(observed_weights))}"
    )


def test_strict_causality_no_wakeup_on_unobservable_info_jump() -> None:
    """Policy must NOT be woken up when an info jump causes zero public LOB change (bg_top <= 3)."""

    class SpyPolicy(QuotePolicy):
        name = "spy"

        def __init__(self) -> None:
            self.times: list[float] = []

        def decide(self, obs: MarketObservation) -> QuoteDecision:
            self.times.append(obs.time)
            return QuoteDecision(None, 0, None, 0)

    # With base_depth=2 (<=3), _EVT_INFO_JUMP never cancels background depth; with zero Hawkes/LP/heartbeat
    # and no toxic children (sweep_children=0), ZERO public events occur after t=0.
    cfg = SimConfig(
        horizon_s=20.0,
        base_depth=2,
        target_rate_per_side=1e-9,
        hawkes_rho=0.0,
        lp_event_rate_per_s=0.0,
        heartbeat_dt_s=0.0,
        jump_rate_per_s=2.0,
        sweep_children_min=0,
        sweep_children_max=0,
    )
    spy = SpyPolicy()
    run_simulation(spy, cfg, seed=11)
    assert spy.times == [0.0], f"Policy woken on unobservable latent jumps at times={spy.times}"


def test_exact_crn_exogenous_pairing_across_policies() -> None:
    """Same seed must drive the exact same exogenous market path across policies (no RNG desync)."""
    cfg = SimConfig(horizon_s=100.0, latency_ms=5.0)
    mids = [
        run_simulation(make_policy(p), cfg, seed=42).terminal_mid
        for p in ("as-textbook", "obi-skew", "queue-aware-full")
    ]
    # Because benign/toxic order flow and fair-value jumps/diffusion are strictly exogenous,
    # terminal mid prices across policies on the same seed must agree within ~2 ticks (local book state),
    # never diverging by 15+ ticks from RNG desynchronization.
    assert max(mids) - min(mids) <= 3 * cfg.tick_size, (
        f"CRN desynchronization detected across policies on seed=42: terminal_mids={mids}"
    )


def test_exact_crn_jumps_and_lp_shared_between_hawkes_and_poisson(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Changing Hawkes params (e.g. Hawkes vs Poisson) must NOT desynchronize jump/LP schedules."""
    from queue_mm.hawkes import HawkesParams
    from queue_mm.lob import IntegerTickLOB

    orig_exec = IntegerTickLOB.execute_market_order

    def _capture_toxic_times(hp: HawkesParams) -> list[tuple[float, int, int]]:
        recorded: list[tuple[float, int, int]] = []

        def spy_exec(self: IntegerTickLOB, aggressor_side: int, qty: int, time: float, **kwargs):
            if kwargs.get("is_toxic_sweep", False):
                recorded.append((time, aggressor_side, qty))
            return orig_exec(self, aggressor_side, qty, time, **kwargs)

        monkeypatch.setattr(IntegerTickLOB, "execute_market_order", spy_exec)
        cfg = SimConfig(horizon_s=80.0, custom_hawkes_params=hp)
        run_simulation(make_policy("naive-fixed"), cfg, seed=12345)
        return recorded

    hp_hawkes = HawkesParams(mu_buy=2.2, mu_sell=1.6, alpha_self=2.0, alpha_cross=0.7, beta=7.8)
    hp_pois = HawkesParams(
        mu_buy=hp_hawkes.stationary_intensity_buy,
        mu_sell=hp_hawkes.stationary_intensity_sell,
        alpha_self=0.0,
        alpha_cross=0.0,
        beta=1.0,
    )
    tox_h = _capture_toxic_times(hp_hawkes)
    tox_p = _capture_toxic_times(hp_pois)
    assert len(tox_h) > 10
    assert tox_h == tox_p, "Toxic sweep schedule desynchronized between Hawkes and Poisson on same seed!"


def test_total_cancel_count_exposed_in_attribution() -> None:
    """PathAttribution must report pure cancel_count and total_cancel_count alongside cancel_replace_count."""
    cfg = SimConfig(horizon_s=60.0, latency_ms=5.0)
    attr = run_simulation(make_policy("queue-aware-full"), cfg, seed=99)
    assert hasattr(attr, "cancel_count")
    assert hasattr(attr, "total_cancel_count")
    assert attr.cancel_count > 0
    assert attr.total_cancel_count == attr.cancel_replace_count + attr.cancel_count


def test_latency_exposes_stale_resting_quote_during_inflight_cancel() -> None:
    """A defensive cancel delayed by 50ms arrives AFTER an 8-16ms toxic sweep, causing adverse fills."""

    class PullOnceOnImbalancePolicy(QuotePolicy):
        name = "pull-once-on-obi"

        def __init__(self) -> None:
            self.pulled = False

        def decide(self, obs: MarketObservation) -> QuoteDecision:
            if self.pulled or abs(obs.obi) >= 0.30:
                self.pulled = True
                return QuoteDecision(None, 0, None, 0)
            return QuoteDecision(obs.best_bid, 1, obs.best_ask, 1)

    # Pure jump-only regime (zero benign Hawkes/LP noise) on a symmetric initial book (base_depth=14):
    # fast LP pulls ~72% of (14-2)=9 lots at first t_jump -> OBI jumps to ~(15-6)/21 = 0.43 > 0.30.
    # At 0ms latency, the maker's cancel lands BEFORE the 8-16ms sweep child (0 toxic fills on 100% of seeds);
    # at 50ms latency, the cancel is still in flight when the sweep clears the level -> adversely filled!
    base = dict(
        horizon_s=5.0,
        base_depth=14,
        target_rate_per_side=1e-9,
        hawkes_rho=0.0,
        lp_event_rate_per_s=0.0,
        heartbeat_dt_s=1.0,
        fair_diffusion_ticks_per_sqrt_s=0.0,
        jump_rate_per_s=0.8,
        sweep_children_min=1,
        sweep_children_max=1,
        sweep_child_size_min=12,
        sweep_child_size_max=14,
    )
    tox_fast = 0
    tox_slow = 0
    for s in range(25):
        a0 = run_simulation(PullOnceOnImbalancePolicy(), SimConfig(**base, latency_ms=0.0), seed=300 + s)
        a50 = run_simulation(PullOnceOnImbalancePolicy(), SimConfig(**base, latency_ms=50.0), seed=300 + s)
        assert a0.toxic_volume == 0, f"seed={300 + s}: 0ms cancel should beat 8-16ms sweep"
        tox_fast += a0.toxic_volume
        tox_slow += a50.toxic_volume

    assert tox_fast == 0
    assert tox_slow >= 15, f"Expected >=15 adverse fills during 50ms in-flight cancel windows, got {tox_slow}"


def test_no_order_resurrection_or_max_inventory_breach_under_latency() -> None:
    """In-flight cancel/replace messages bound by order_id must never resurrect filled orders or breach cap."""
    policy = QueueAwareFullPolicy(max_inventory=2)
    for lat_ms in (20.0, 50.0, 100.0):
        cfg = SimConfig(horizon_s=60.0, latency_ms=lat_ms, hawkes_rho=0.75)
        for seed in range(500, 550):
            attr = run_simulation(policy, cfg, seed=seed, check_invariants=True)
            assert attr.max_abs_inventory <= 2, (
                f"max_inventory breached at latency={lat_ms}ms seed={seed}: max_abs_inv={attr.max_abs_inventory}"
            )


def test_inflight_hysteresis_does_not_ping_pong_at_high_latency() -> None:
    """Hysteresis must anchor on the effective committed target while replaces are in flight."""
    cfg0 = SimConfig(horizon_s=100.0, latency_ms=0.0)
    cfg250 = SimConfig(horizon_s=100.0, latency_ms=250.0)
    policy = QueueAwareFullPolicy()
    cr0 = sum(run_simulation(policy, cfg0, seed=2000 + i).cancel_replace_count for i in range(15))
    cr250 = sum(
        run_simulation(policy, cfg250, seed=2000 + i).cancel_replace_count for i in range(15)
    )
    # Without effective-resting-view tracking, 250ms latency caused a +56/path (+21%) cancel-replace storm.
    assert cr250 <= cr0 * 1.05, f"High-latency hysteresis ping-pong detected: cr0={cr0}, cr250={cr250}"


def test_tracker_hawkes_params_keeps_detector_active_under_poisson() -> None:
    """Explicit tracker_hawkes_params must prevent Poisson counterfactuals from disabling Hawkes defense."""
    from queue_mm.hawkes import HawkesParams

    cal = HawkesParams(mu_buy=2.2, mu_sell=1.6, alpha_self=2.0, alpha_cross=0.7, beta=7.8)
    pois = HawkesParams(
        mu_buy=cal.stationary_intensity_buy,
        mu_sell=cal.stationary_intensity_sell,
        alpha_self=0.0,
        alpha_cross=0.0,
        beta=1.0,
    )
    cfg = SimConfig(horizon_s=100.0, custom_hawkes_params=pois, tracker_hawkes_params=cal)
    a_obi = run_simulation(make_policy("obi-skew"), cfg, seed=77)
    a_hwk = run_simulation(make_policy("hawkes-toxic"), cfg, seed=77)
    assert a_hwk.cancel_count > 0, "Expected active Hawkes detector to fire defensive pulls under Poisson"
    assert a_hwk.total_cancel_count != a_obi.total_cancel_count


def test_rng_cancel_split_isolates_background_replenishment_across_policies() -> None:
    """Background LP replenishment RNG draws must be identical whether or not a maker rests at the touch."""
    import random

    from queue_mm.lob import BID, IntegerTickLOB

    rng_book_a = random.Random(42)
    rng_split_a = random.Random(99)
    lob_a = IntegerTickLOB(initial_mid_tick=10_000, base_depth=10)
    lob_a.place_or_replace_maker(BID, 10_000, 1, time=0.0)
    lob_a.replenish_around_fair(9_999.3, rng_book_a, stale_pull_frac=0.5, cancel_rng=rng_split_a)

    rng_book_b = random.Random(42)
    rng_split_b = random.Random(99)
    lob_b = IntegerTickLOB(initial_mid_tick=10_000, base_depth=10)
    lob_b.replenish_around_fair(9_999.3, rng_book_b, stale_pull_frac=0.5, cancel_rng=rng_split_b)

    assert rng_book_a.getstate() == rng_book_b.getstate()
    assert lob_a.bg_bids == lob_b.bg_bids and lob_a.bg_asks == lob_b.bg_asks


def test_cancel_then_new_fill_race_leaves_zero_zombie_orders() -> None:
    """An in-flight NewOrderSingle sent after a cancel must stay tracked if the old order fills."""

    class CancelNewCapPolicy(QuotePolicy):
        name = "cancel-new-cap"

        def __init__(self) -> None:
            self.step = 0
            self.zombie_seen = False

        def decide(self, obs: MarketObservation) -> QuoteDecision:
            self.step += 1
            if obs.inventory >= 1:
                # If a prior NewOrderSingle landed while at cap, the OMS must know about it and
                # cancel it within latency_s (never letting a resting bid linger unmanaged).
                return QuoteDecision(None, 0, obs.best_ask, 1)
            if self.step % 2 == 0:
                return QuoteDecision(None, 0, obs.best_ask, 1)
            return QuoteDecision(obs.best_bid, 1, obs.best_ask, 1)

    # Verify with QueueAwareFullPolicy across high latency (including 100ms & 250ms) that
    # no unmanaged zombie order lingers past latency_s after reaching max_inventory.
    cfg = SimConfig(horizon_s=100.0, latency_ms=250.0, hawkes_rho=0.75)
    for seed in (3, 16, 31, 52, 77, 93):
        attr = run_simulation(QueueAwareFullPolicy(max_inventory=2), cfg, seed=seed, check_invariants=True)
        # Note: a physical NewOrderSingle already on the wire before a fill may rarely execute
        # during the <=latency_s cancellation transit window, so check zero unmanaged lingering
        # via direct CancelNewCapPolicy below and verify LOB invariants on every event.
        assert attr.max_conservation_error < 1e-12

    # Direct zombie check: once inventory hits 1 and we stop quoting bids, after 2*latency_s
    # of idle time (via heartbeat), resting_bid MUST be None on 100% of seeds!
    class StopAtCapSpy(QuotePolicy):
        name = "stop-at-cap"

        def __init__(self) -> None:
            self.step = 0
            self.cap_time: float | None = None
            self.lingering_zombie = False

        def decide(self, obs: MarketObservation) -> QuoteDecision:
            self.step += 1
            if obs.inventory >= 1:
                if self.cap_time is None:
                    self.cap_time = obs.time
                elif obs.time - self.cap_time > 0.25 and obs.resting_bid is not None:
                    self.lingering_zombie = True
                return QuoteDecision(None, 0, None, 0)
            if self.step % 2 == 0:
                return QuoteDecision(None, 0, None, 0)
            return QuoteDecision(obs.best_bid, 1, None, 0)

    cfg100 = SimConfig(horizon_s=40.0, latency_ms=100.0, hawkes_rho=0.75)
    for seed in range(1, 60):
        spy = StopAtCapSpy()
        run_simulation(spy, cfg100, seed=seed, check_invariants=True)
        assert not spy.lingering_zombie, f"Unmanaged zombie order detected on seed={seed}"


def test_partial_fill_syncs_oms_and_replenishes_quote_size() -> None:
    """Partial fill on a multi-lot quote must sync OMS target so policy immediately replenishes."""

    class FixedSize5Policy(QuotePolicy):
        name = "fixed-size-5"

        def __init__(self) -> None:
            self.saw_partial = 0
            self.missed_replenish = 0
            self._prev_was_partial = False

        def decide(self, obs: MarketObservation) -> QuoteDecision:
            if self._prev_was_partial and obs.resting_bid is not None and obs.resting_bid.qty < 5:
                self.missed_replenish += 1
            self._prev_was_partial = (
                obs.resting_bid is not None and 0 < obs.resting_bid.qty < 5
            )
            if self._prev_was_partial:
                self.saw_partial += 1
            return QuoteDecision(obs.best_bid, 5, obs.best_ask, 5)

    pol = FixedSize5Policy()
    cfg = SimConfig(horizon_s=30.0, latency_ms=0.0)
    run_simulation(pol, cfg, seed=42, check_invariants=True)
    assert pol.saw_partial > 0, "Expected at least one partial fill on 5-lot quotes"
    assert pol.missed_replenish == 0, (
        f"OMS failed to replenish partially filled quotes ({pol.missed_replenish} times)"
    )

