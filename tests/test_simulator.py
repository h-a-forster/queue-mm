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

