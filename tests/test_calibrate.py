"""Tests for exact O(N) bivariate Hawkes MLE, analytical gradients, KS time-rescaling, and Deribit aggregation."""

from __future__ import annotations

import math
import random

import numpy as np

from queue_mm.calibrate import (
    aggregate_deribit_trades,
    bivariate_compensator_increments,
    coalesce_same_side_events,
    evaluate_goodness_of_fit,
    fano_factor,
    fit_bivariate_hawkes_mle,
    hawkes_log_likelihood_and_grad,
    ks_test_exp1,
)
from queue_mm.hawkes import BUY, SELL, BivariateHawkesProcess, HawkesParams


def test_hawkes_log_likelihood_analytical_gradient_matches_finite_diff() -> None:
    """Analytical O(N) gradient must match central finite differences to < 1e-6 across all 5 params."""
    true_params = HawkesParams(
        mu_buy=1.2,
        mu_sell=0.9,
        alpha_self=1.4,
        alpha_cross=0.35,
        beta=2.5,
    )
    horizon = 60.0
    events = BivariateHawkesProcess(true_params).simulate(horizon, random.Random(101), burn_in=0.0)
    times = np.fromiter((t for t, _ in events), dtype=np.float64, count=len(events))
    sides = np.fromiter((s for _, s in events), dtype=np.int8, count=len(events))

    theta = np.array([1.1, 0.85, 1.3, 0.4, 2.2], dtype=np.float64)
    _ll, grad = hawkes_log_likelihood_and_grad(times, sides, horizon, *theta)

    eps = 1e-6
    fd = np.zeros(5, dtype=np.float64)
    for j in range(5):
        tp = theta.copy()
        tm = theta.copy()
        tp[j] += eps
        tm[j] -= eps
        ll_p, _ = hawkes_log_likelihood_and_grad(times, sides, horizon, *tp)
        ll_m, _ = hawkes_log_likelihood_and_grad(times, sides, horizon, *tm)
        fd[j] = (ll_p - ll_m) / (2.0 * eps)

    rel_err = np.abs(grad - fd) / np.maximum(1.0, np.abs(fd))
    assert float(np.max(rel_err)) < 1e-6, f"Grad mismatch: analytical={grad}, fd={fd}, rel={rel_err}"


def test_hawkes_mle_recovers_synthetic_ground_truth_and_passes_ks() -> None:
    """Exact O(N) BFGS MLE must accurately recover synthetic asymmetric bivariate Hawkes parameters."""
    truth = HawkesParams(
        mu_buy=1.50,
        mu_sell=1.00,
        alpha_self=1.80,
        alpha_cross=0.45,
        beta=3.50,
    )
    horizon = 1500.0
    events = BivariateHawkesProcess(truth).simulate(horizon, random.Random(2026), burn_in=0.0)
    fit = fit_bivariate_hawkes_mle(events, horizon)

    assert fit.converged
    p = fit.params
    assert abs(p.mu_buy - truth.mu_buy) / truth.mu_buy < 0.12
    assert abs(p.mu_sell - truth.mu_sell) / truth.mu_sell < 0.12
    assert abs(p.branching_ratio - truth.branching_ratio) < 0.05
    assert abs(p.alpha_self - truth.alpha_self) / truth.alpha_self < 0.15
    assert abs(p.alpha_cross - truth.alpha_cross) / truth.alpha_cross < 0.25
    assert abs(p.beta - truth.beta) / truth.beta < 0.15

    # Must overwhelmingly beat the Poisson null
    assert fit.log_likelihood > fit.poisson_log_likelihood + 300.0
    assert fit.bic_hawkes < fit.bic_poisson - 500.0

    # Time-rescaling Exp(1) KS test must pass for fitted Hawkes and fail for Poisson
    tot_h, buy_h, sell_h = bivariate_compensator_increments(events, p)
    d_h, p_h = ks_test_exp1(tot_h)
    _db, p_b = ks_test_exp1(buy_h)
    _ds, p_s = ks_test_exp1(sell_h)
    assert p_h > 0.05, f"Fitted Hawkes failed total KS test: D={d_h:.4f}, p={p_h:.4f}"
    assert p_b > 0.05 and p_s > 0.05, f"Per-side KS failed: buy_p={p_b:.4f}, sell_p={p_s:.4f}"

    gof = evaluate_goodness_of_fit(events, horizon, fit, mc_replications=10, seed=7)
    assert gof["time_rescaling"]["poisson"]["total"]["p_value"] < 1e-6
    assert gof["sign_acf"]["empirical"]["1"] > 0.10
    assert gof["fano_factor"]["empirical"]["5.0"] > 2.0


def test_ks_test_exp1_calibrated_and_rejects_non_exp() -> None:
    rng = random.Random(42)
    exp1_samples = np.array([-math.log(max(1e-15, rng.random())) for _ in range(2000)])
    d_good, p_good = ks_test_exp1(exp1_samples)
    assert d_good < 0.04 and p_good > 0.10

    uniform_samples = np.array([rng.random() * 2.0 for _ in range(1000)])
    d_bad, p_bad = ks_test_exp1(uniform_samples)
    assert d_bad > 0.15 and p_bad < 1e-10


def test_deribit_trade_aggregation_and_coalescence() -> None:
    """Simultaneous fills with identical nanosecond starbase_timestamp & direction collapse to 1 order."""
    raw = [
        {
            "trade_seq": 10,
            "timestamp": 1700000000000,
            "starbase_timestamp": 1700000000000100000,
            "direction": "buy",
            "price": 50000.5,
            "amount": 1000.0,
        },
        {
            "trade_seq": 11,
            "timestamp": 1700000000000,
            "starbase_timestamp": 1700000000000100000,  # same exact ns & side -> same sweep
            "direction": "buy",
            "price": 50000.5,
            "amount": 2500.0,
        },
        {
            "trade_seq": 12,
            "timestamp": 1700000000002,
            "starbase_timestamp": 1700000000002100000,  # +2 ms same side
            "direction": "buy",
            "price": 50001.0,
            "amount": 500.0,
        },
        {
            "trade_seq": 13,
            "timestamp": 1700000000003,
            "starbase_timestamp": 1700000000003100000,  # +3 ms opposite side
            "direction": "sell",
            "price": 50000.0,
            "amount": 1200.0,
        },
    ]
    events, sizes, horizon_s, meta = aggregate_deribit_trades(raw)
    assert meta["raw_trade_prints"] == 4
    assert meta["aggregated_aggressive_orders"] == 3
    assert len(events) == 3
    assert sizes == [3500.0, 500.0, 1200.0]
    assert [s for _, s in events] == [BUY, BUY, SELL]
    assert events[0][0] == 0.0
    assert events[1][0] > events[0][0]
    assert events[2][0] > events[1][0]
    assert horizon_s >= events[-1][0]

    # Coalescing with 5 ms window collapses the +2 ms same-side buy but keeps the +3 ms sell
    waves = coalesce_same_side_events(events, 0.005)
    assert len(waves) == 2
    assert [s for _, s in waves] == [BUY, SELL]
    assert fano_factor([t for t, _ in waves], max(10.0, horizon_s), 5.0) >= 0.0
