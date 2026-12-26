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


def test_hawkes_ll_and_grad_exact_vs_naive_o_n2_including_simultaneous_ties() -> None:
    """O(N) LL & grad must match strict t_j < t_i naive O(N^2) and be invariant to tie ordering."""
    # Asymmetric parameters with simultaneous ties (dt == 0) across both same-side & opposite-side
    times = np.array([0.0, 0.25, 0.25, 0.25, 0.8, 0.8, 1.5, 2.0], dtype=np.float64)
    sides = np.array([BUY, BUY, SELL, BUY, SELL, SELL, BUY, SELL], dtype=np.int8)
    horizon = 2.5
    mu_b, mu_s, a_s, a_c, beta = 1.6, 0.9, 2.2, 0.55, 3.4

    ll_fast, g_fast = hawkes_log_likelihood_and_grad(times, sides, horizon, mu_b, mu_s, a_s, a_c, beta)

    # Independent strict-t_j < t_i naive O(N^2) reference
    ll_sum = 0.0
    g_mub = g_mus = g_as = g_ac = g_beta = 0.0
    for i in range(len(times)):
        ti, si = float(times[i]), int(sides[i])
        rb = rs = drb = drs = 0.0
        for j in range(len(times)):
            tj = float(times[j])
            if tj < ti:
                dt = ti - tj
                e = math.exp(-beta * dt)
                if int(sides[j]) == BUY:
                    rb += e
                    drb += -dt * e
                else:
                    rs += e
                    drs += -dt * e
        if si == BUY:
            lam = mu_b + a_s * rb + a_c * rs
            ll_sum += math.log(lam)
            g_mub += 1.0 / lam
            g_as += rb / lam
            g_ac += rs / lam
            g_beta += (a_s * drb + a_c * drs) / lam
        else:
            lam = mu_s + a_c * rb + a_s * rs
            ll_sum += math.log(lam)
            g_mus += 1.0 / lam
            g_as += rs / lam
            g_ac += rb / lam
            g_beta += (a_c * drb + a_s * drs) / lam

    comp = (mu_b + mu_s) * horizon
    dg_a = 0.0
    dg_b = 0.0
    for ti in times:
        tau = horizon - float(ti)
        x = beta * tau
        g_i = (1.0 - math.exp(-x)) / beta
        dg_i = (x * math.exp(-x) - (1.0 - math.exp(-x))) / (beta * beta)
        comp += (a_s + a_c) * g_i
        dg_a += g_i
        dg_b += (a_s + a_c) * dg_i

    ll_ref = ll_sum - comp
    g_ref = np.array(
        [g_mub - horizon, g_mus - horizon, g_as - dg_a, g_ac - dg_a, g_beta - dg_b],
        dtype=np.float64,
    )
    assert abs(ll_fast - ll_ref) < 1e-12, f"LL mismatch on ties: {ll_fast} vs {ll_ref}"
    assert float(np.max(np.abs(g_fast - g_ref))) < 1e-12, f"Grad mismatch on ties: {g_fast} vs {g_ref}"

    # Reversing the order within the t=0.25 tie group (BUY, SELL, BUY -> SELL, BUY, BUY) must be invariant
    sides_perm = np.array([BUY, SELL, BUY, BUY, SELL, SELL, BUY, SELL], dtype=np.int8)
    ll_perm, g_perm = hawkes_log_likelihood_and_grad(
        times, sides_perm, horizon, mu_b, mu_s, a_s, a_c, beta
    )
    assert abs(ll_perm - ll_fast) < 1e-12
    assert float(np.max(np.abs(g_perm - g_fast))) < 1e-12


def test_dead_time_hawkes_grad_mle_recovery_and_ks() -> None:
    """Type-I per-side dead-time LL gradient matches FD, recovers unbiased beta, and passes Exp(1) KS."""
    truth = HawkesParams(mu_buy=2.2, mu_sell=1.7, alpha_self=2.5, alpha_cross=0.7, beta=10.0)
    dead_time_s = 0.005
    raw_evs = BivariateHawkesProcess(truth).simulate(1200.0, random.Random(31415), burn_in=20.0)
    coal_evs = coalesce_same_side_events(raw_evs, dead_time_s)

    # 1. Exact central finite-difference gradient check on dead_time_s > 0
    sub = coal_evs[:200]
    sub_h = sub[-1][0] + 0.5
    times = np.fromiter((t for t, _ in sub), dtype=np.float64, count=len(sub))
    sides = np.fromiter((s for _, s in sub), dtype=np.int8, count=len(sub))
    theta = np.array([2.0, 1.5, 2.1, 0.8, 8.5], dtype=np.float64)
    _ll, grad = hawkes_log_likelihood_and_grad(
        times, sides, sub_h, *theta, dead_time_s=dead_time_s
    )
    eps = 1e-6
    fd = np.zeros(5, dtype=np.float64)
    for j in range(5):
        tp, tm = theta.copy(), theta.copy()
        tp[j] += eps
        tm[j] -= eps
        fd[j] = (
            hawkes_log_likelihood_and_grad(times, sides, sub_h, *tp, dead_time_s=dead_time_s)[0]
            - hawkes_log_likelihood_and_grad(times, sides, sub_h, *tm, dead_time_s=dead_time_s)[0]
        ) / (2.0 * eps)
    rel_err = np.abs(grad - fd) / np.maximum(1.0, np.abs(fd))
    assert float(np.max(rel_err)) < 1e-6, f"Dead-time grad mismatch: {grad} vs {fd}"

    # 2. Unbiased MLE recovery & Exp(1) KS pass on dead-time-censored synthetic data
    fit = fit_bivariate_hawkes_mle(coal_evs, 1200.0, dead_time_s=dead_time_s)
    assert fit.converged
    assert abs(fit.params.branching_ratio - truth.branching_ratio) < 0.05
    assert abs(fit.params.beta - truth.beta) / truth.beta < 0.20
    tot, buy, sell = bivariate_compensator_increments(coal_evs, fit.params, dead_time_s=dead_time_s)
    assert ks_test_exp1(tot)[1] > 0.05
    assert ks_test_exp1(buy)[1] > 0.05
    assert ks_test_exp1(sell)[1] > 0.05


def test_coalesce_per_side_across_intervening_opposite_and_t0_boundary_gof() -> None:
    """Per-side coalescence must track buy/sell independently and GOF must exclude t0=0 anchor zero."""
    evs = [(0.0, BUY), (0.001, SELL), (0.002, BUY), (0.004, SELL), (0.006, BUY), (0.012, SELL)]
    waves = coalesce_same_side_events(evs, 0.005)
    # Buy at 0.002 is < 5ms after Buy at 0.000 (even with Sell at 0.001 in between) -> coalesced!
    # Sell at 0.004 is < 5ms after Sell at 0.001 -> coalesced!
    assert waves == [(0.0, BUY), (0.001, SELL), (0.006, BUY), (0.012, SELL)]

    # Verify BFGS converges cleanly on pure Poisson (boundary rho -> 0) and enforces rho < 0.995 on bursts
    pois_evs = BivariateHawkesProcess(HawkesParams(2.0, 1.5, 0.0, 0.0, 1.0)).simulate(
        300.0, random.Random(99)
    )
    fit_p = fit_bivariate_hawkes_mle(pois_evs, 300.0)
    assert fit_p.converged, f"BFGS failed to converge on Poisson: gnorm={fit_p.grad_norm:.3e}"
    assert fit_p.params.branching_ratio < 0.25

    # Verify t_0 == 0.0 anchor does not leave a deterministic zero in GOF QQ quantiles
    anchored = [(0.0, BUY)] + [(t + 0.05, s) for t, s in pois_evs[:80]]
    h_anc = anchored[-1][0] + 0.1
    fit_anc = fit_bivariate_hawkes_mle(anchored, h_anc)
    gof_anc = evaluate_goodness_of_fit(anchored, h_anc, fit_anc, mc_replications=5, seed=1)
    assert gof_anc["time_rescaling"]["hawkes"]["total"]["ks_stat"] < 0.25
    assert gof_anc["time_rescaling"]["qq_exp1"]["hawkes_empirical"][0] > 0.0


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


def test_dead_time_likelihood_rejects_refractory_violation_and_zero_active_duration() -> None:
    """Dead-time LL must return -inf on refractory violations and MLE must guard zero active duration."""
    import pytest

    bad_events = [(0.0, BUY), (0.001, BUY), (0.002, BUY), (0.003, BUY), (0.050, SELL)]
    times = np.array([t for t, _ in bad_events], dtype=np.float64)
    sides = np.array([s for _, s in bad_events], dtype=np.int8)
    ll, _ = hawkes_log_likelihood_and_grad(times, sides, 0.1, 1.0, 1.0, 1.0, 0.2, 5.0, dead_time_s=0.01)
    assert ll == -math.inf

    with pytest.raises(ValueError, match="refractory"):
        fit_bivariate_hawkes_mle(bad_events, 0.1, dead_time_s=0.01)

    zero_act = [(0.0, BUY), (0.0, SELL), (0.01, BUY), (0.01, SELL), (0.02, BUY), (0.02, SELL)]
    with pytest.raises(ValueError, match="Active non-refractory"):
        fit_bivariate_hawkes_mle(zero_act, 0.02, dead_time_s=0.01)


def test_bfgs_does_not_claim_false_convergence_on_ill_conditioned_objective() -> None:
    """Box-aware BFGS must never claim converged=True while projected ||grad||_inf >> gtol."""
    from queue_mm.calibrate import _bfgs_minimize

    def obj(z: np.ndarray) -> tuple[float, np.ndarray]:
        x0, x1 = float(z[0]), float(z[1])
        val = 1e7 + 1e-4 * (x0 - 10.0) ** 2 + 1e6 * (x1 - x0 * x0) ** 2
        g0 = 2e-4 * (x0 - 10.0) - 4e6 * x0 * (x1 - x0 * x0)
        g1 = 2e6 * (x1 - x0 * x0)
        return val, np.array([g0, g1], dtype=np.float64)

    _z, _f, g, conv, _it = _bfgs_minimize(
        obj,
        np.array([1.0, 1.0]),
        z_lo=np.array([-50.0, -50.0]),
        z_hi=np.array([50.0, 50.0]),
        max_iter=20,
        gtol=1e-6,
    )
    if conv:
        assert float(np.linalg.norm(g, ord=np.inf)) < 1e-6


def test_fano_factor_non_dyadic_bin_width_no_extra_empty_bin() -> None:
    """Non-dyadic bin widths (e.g. 0.3s over 300s) must not append an extra empty bin beyond horizon."""
    # Put exactly 2 events in every 0.3s bin across [0, 300.0) -> variance MUST be exactly 0.0!
    times = [i * 0.3 + off for i in range(1000) for off in (0.05, 0.20)]
    assert fano_factor(times, 300.0, 0.3) == 0.0


def test_single_sided_gof_and_interleaved_deribit_ties_and_extreme_scale_mle() -> None:
    """Single-sided tapes yield finite GOF, interleaved ties merge cleanly, and tiny-T MLE beats Poisson."""
    # 1. Single-sided (all BUY) tape -> no NaNs in GOF
    rng = random.Random(7)
    evs_buy = sorted((rng.random() * 10.0, BUY) for _ in range(40))
    fit_b = fit_bivariate_hawkes_mle(evs_buy, 10.0)
    gof_b = evaluate_goodness_of_fit(evs_buy, 10.0, fit_b, mc_replications=4, seed=1)
    assert math.isfinite(gof_b["time_rescaling"]["hawkes"]["sell"]["mean"])
    assert math.isfinite(gof_b["time_rescaling"]["poisson"]["sell"]["mean"])

    # 2. Interleaved identical-timestamp fills (buy, sell, buy) merge into 2 simultaneous orders
    raw = [
        {"trade_seq": 1, "timestamp": 1700000000000, "direction": "buy", "price": 100.0, "amount": 10.0},
        {"trade_seq": 2, "timestamp": 1700000000000, "direction": "sell", "price": 100.0, "amount": 20.0},
        {"trade_seq": 3, "timestamp": 1700000000000, "direction": "buy", "price": 100.0, "amount": 30.0},
    ]
    evs_i, sizes_i, _h_i, meta_i = aggregate_deribit_trades(raw)
    assert meta_i["aggregated_aggressive_orders"] == 2
    assert evs_i == [(0.0, BUY), (0.0, SELL)]
    assert sizes_i == [40.0, 20.0]

    # 3. Extreme microsecond timescale (T = 1e-5) dynamically expands box bounds so Hawkes >= Poisson LL
    tiny_evs = [(i * 1e-6, BUY if i % 2 == 0 else SELL) for i in range(1, 10)]
    fit_tiny = fit_bivariate_hawkes_mle(tiny_evs, 1e-5)
    assert fit_tiny.log_likelihood >= fit_tiny.poisson_log_likelihood - 1e-3
