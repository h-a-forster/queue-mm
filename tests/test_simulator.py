"""Behavioral tests for quoting policies, latency degradation, and inventory caps."""

from __future__ import annotations

from queue_mm.policies import QueueAwareFullPolicy, make_policy
from queue_mm.simulator import SimConfig, run_simulation


def test_hard_inventory_cap_respected_at_zero_latency() -> None:
    cfg = SimConfig(horizon_s=60.0, latency_ms=0.0, hawkes_rho=0.75)
    policy = QueueAwareFullPolicy(max_inventory=4)
    for seed in range(10):
        attr = run_simulation(policy, cfg, seed=500 + seed)
        # Because maker quotes 1 lot at a time with 0 latency, |I_t| can never exceed cap
        assert attr.max_abs_inventory <= 4


def test_policy_factory_unknown_raises() -> None:
    import pytest

    with pytest.raises(ValueError, match="Unknown policy"):
        make_policy("does-not-exist")
