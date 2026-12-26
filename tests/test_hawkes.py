"""Analytical verification tests for the bivariate Hawkes Ogata thinning simulator."""

from __future__ import annotations

import math
import random

import numpy as np
import pytest

from queue_mm.hawkes import (
    BUY,
    SELL,
    BivariateHawkesProcess,
    HawkesParams,
    OnlineHawkesTracker,
    compensator_increments,
    empirical_sign_autocorrelation,
)


def _ks_stat_exp1(samples: np.ndarray) -> float:
    """One-sample Kolmogorov-Smirnov D statistic against exact Exp(1) CDF 1 - exp(-x)."""
    x = np.sort(samples)
    n = x.size
    cdf = 1.0 - np.exp(-x)
    i = np.arange(1, n + 1, dtype=np.float64)
    d_plus = np.max(i / n - cdf)
    d_minus = np.max(cdf - (i - 1.0) / n)
    return float(max(d_plus, d_minus))


@pytest.mark.parametrize("rho", [0.0, 0.3, 0.6, 0.8])
def test_hawkes_stationary_intensity_matches_analytical(rho: float) -> None:
    """Empirical event rate matches analytical stationary intensity mu / (1 - rho)."""
    target_rate = 1.5
    params = HawkesParams.from_target_rate(target_rate_per_side=target_rate, rho=rho, beta=2.0)
    assert abs(params.branching_ratio - rho) < 1e-12
    assert abs(params.stationary_intensity_buy - target_rate) < 1e-12
    assert abs(params.stationary_intensity_sell - target_rate) < 1e-12

    proc = BivariateHawkesProcess(params)
    rng = random.Random(1000 + int(rho * 100))
    horizon = 12_000.0
    events = proc.simulate(horizon, rng, burn_in=60.0)

    n_buy = sum(1 for _, s in events if s == BUY)
    n_sell = sum(1 for _, s in events if s == SELL)
    emp_buy = n_buy / horizon
    emp_sell = n_sell / horizon

    # Asymptotic standard error of empirical intensity for a symmetric Hawkes process
    # scales as sqrt(lambda / T) / (1 - rho). Require within 4.0 SEs.
    se = math.sqrt(target_rate / horizon) / (1.0 - rho)
    assert abs(emp_buy - target_rate) < 4.0 * se, f"rho={rho}: emp_buy={emp_buy}, se={se:.4f}"
    assert abs(emp_sell - target_rate) < 4.0 * se, f"rho={rho}: emp_sell={emp_sell}, se={se:.4f}"


def test_hawkes_sign_autocorrelation_and_overdispersion() -> None:
    """Self-exciting Hawkes produces positive sign autocorrelation & Fano > 1 vs Poisson."""
    rng_p = random.Random(123)
    rng_h = random.Random(456)
    horizon = 5000.0

    p_poisson = HawkesParams.from_target_rate(1.5, rho=0.0, beta=2.0)
    p_hawkes = HawkesParams.from_target_rate(1.5, rho=0.7, beta=2.0, self_share=0.85)

    ev_p = BivariateHawkesProcess(p_poisson).simulate(horizon, rng_p, burn_in=20.0)
    ev_h = BivariateHawkesProcess(p_hawkes).simulate(horizon, rng_h, burn_in=20.0)

    acf1_p = empirical_sign_autocorrelation(ev_p, lag=1)
    acf1_h = empirical_sign_autocorrelation(ev_h, lag=1)
    acf2_h = empirical_sign_autocorrelation(ev_h, lag=2)

    assert abs(acf1_p) < 0.04, f"Poisson sign ACF should be ~0, got {acf1_p}"
    assert acf1_h > 0.15, f"Hawkes lag-1 sign ACF should be strongly positive, got {acf1_h}"
    assert 0.05 < acf2_h < acf1_h, f"Hawkes sign ACF should decay with lag: {acf1_h}, {acf2_h}"

    # Count overdispersion (Fano factor Var(N)/E[N] in 5s bins)
    bins = np.arange(0.0, horizon + 1e-9, 5.0)
    c_p, _ = np.histogram([t for t, _ in ev_p], bins=bins)
    c_h, _ = np.histogram([t for t, _ in ev_h], bins=bins)
    fano_p = float(np.var(c_p) / np.mean(c_p))
    fano_h = float(np.var(c_h) / np.mean(c_h))

    assert 0.85 < fano_p < 1.15, f"Poisson Fano factor should be ~1, got {fano_p}"
    assert fano_h > 3.0, f"Hawkes (rho=0.7) Fano factor should be >> 1, got {fano_h}"


def test_hawkes_time_rescaling_theorem_exact_exp1() -> None:
    """Exact Ogata thinning must satisfy the time-rescaling theorem: Delta Lambda ~ i.i.d. Exp(1)."""
    params = HawkesParams.from_target_rate(1.5, rho=0.65, beta=2.0, self_share=0.85)
    events = BivariateHawkesProcess(params).simulate(horizon=2500.0, rng=random.Random(777), burn_in=0.0)
    inc = compensator_increments(events, params)

    assert inc.size > 5000
    assert abs(float(np.mean(inc)) - 1.0) < 0.03
    assert abs(float(np.std(inc)) - 1.0) < 0.04
    ks_d = _ks_stat_exp1(inc)
    # Critical value at alpha=0.01 is 1.63 / sqrt(n)
    crit_01 = 1.63 / math.sqrt(inc.size)
    assert ks_d < crit_01, f"Time-rescaling KS statistic {ks_d:.4f} exceeded 1% critical {crit_01:.4f}"


def test_online_hawkes_tracker_matches_exact_kernel() -> None:
    params = HawkesParams.from_target_rate(1.5, rho=0.6, beta=2.0, self_share=0.85)
    tracker = OnlineHawkesTracker(params)
    lam_b0, lam_s0 = tracker.decay_to(0.0)
    assert lam_b0 == params.mu_buy and lam_s0 == params.mu_sell

    lam_b1, lam_s1 = tracker.observe_trade(1.0, BUY)
    assert abs(lam_b1 - (params.mu_buy + params.alpha_self)) < 1e-12
    assert abs(lam_s1 - (params.mu_sell + params.alpha_cross)) < 1e-12

    lam_b2, lam_s2 = tracker.decay_to(2.0)
    d = math.exp(-params.beta * 1.0)
    assert abs(lam_b2 - (params.mu_buy + params.alpha_self * d)) < 1e-12
    assert abs(lam_s2 - (params.mu_sell + params.alpha_cross * d)) < 1e-12


def test_hawkes_rejects_nonstationary_params() -> None:
    with pytest.raises(ValueError, match="non-stationary"):
        HawkesParams(mu_buy=1.0, mu_sell=1.0, alpha_self=1.5, alpha_cross=0.6, beta=2.0)


def test_online_hawkes_tracker_rejects_backwards_time() -> None:
    params = HawkesParams.from_target_rate(1.5, rho=0.6, beta=2.0, self_share=0.85)
    tracker = OnlineHawkesTracker(params)
    tracker.decay_to(2.0)
    with pytest.raises(ValueError, match="non-decreasing"):
        tracker.decay_to(1.5)


def test_hawkes_bivariate_per_side_time_rescaling_exp1() -> None:
    """Verify per-dimension compensators (buy and sell separately) both follow Exp(1)."""
    params = HawkesParams.from_target_rate(1.5, rho=0.65, beta=2.0, self_share=0.88)
    events = BivariateHawkesProcess(params).simulate(
        horizon=3000.0, rng=random.Random(909), burn_in=0.0
    )

    # Integrate lambda_b(u) between consecutive BUY events and lambda_s(u) between consecutive SELL events
    inc_buy: list[float] = []
    inc_sell: list[float] = []
    acc_b = 0.0
    acc_s = 0.0
    t_prev = 0.0
    r_b = 0.0
    r_s = 0.0
    a_s, a_c, beta = params.alpha_self, params.alpha_cross, params.beta

    for t_k, side in events:
        dt = t_k - t_prev
        decay = math.exp(-beta * dt)
        factor = (1.0 - decay) / beta
        acc_b += params.mu_buy * dt + (a_s * r_b + a_c * r_s) * factor
        acc_s += params.mu_sell * dt + (a_c * r_b + a_s * r_s) * factor
        r_b *= decay
        r_s *= decay
        if side == BUY:
            inc_buy.append(acc_b)
            acc_b = 0.0
            r_b += 1.0
        else:
            inc_sell.append(acc_s)
            acc_s = 0.0
            r_s += 1.0
        t_prev = t_k

    for label, arr in (("buy", np.array(inc_buy)), ("sell", np.array(inc_sell))):
        assert arr.size > 3000
        assert abs(float(np.mean(arr)) - 1.0) < 0.035, f"{label} mean={np.mean(arr):.4f}"
        ks_d = _ks_stat_exp1(arr)
        crit_01 = 1.63 / math.sqrt(arr.size)
        assert ks_d < crit_01, f"{label} KS={ks_d:.4f} >= crit={crit_01:.4f}"


def test_type_i_dead_time_simulation_passes_exact_exp1_ks() -> None:
    """Exact Type-I dead-time Ogata thinning must satisfy Exp(1) time-rescaling even at high rho/rate."""
    from queue_mm.calibrate import bivariate_compensator_increments, ks_test_exp1

    params = HawkesParams(mu_buy=5.0, mu_sell=5.0, alpha_self=14.0, alpha_cross=3.0, beta=20.0)
    dead_time_s = 0.010
    events = BivariateHawkesProcess(params).simulate(
        horizon=400.0, rng=random.Random(1234), burn_in=0.0, dead_time_s=dead_time_s
    )
    assert len(events) > 2000

    # Verify strict per-side refractory spacing
    last_b = -math.inf
    last_s = -math.inf
    for t_ev, s_ev in events:
        if s_ev == BUY:
            assert t_ev - last_b >= dead_time_s - 1e-12
            last_b = t_ev
        else:
            assert t_ev - last_s >= dead_time_s - 1e-12
            last_s = t_ev

    tot, buy, sell = bivariate_compensator_increments(events, params, dead_time_s=dead_time_s)
    assert abs(float(np.mean(tot)) - 1.0) < 0.03
    assert ks_test_exp1(tot)[1] > 0.05
    assert ks_test_exp1(buy)[1] > 0.05
    assert ks_test_exp1(sell)[1] > 0.05


def test_hawkes_input_guards_and_small_dt_precision() -> None:
    """Validate NaN/Inf guards, lag/horizon/side/weight checks, and expm1 small-dt precision."""
    with pytest.raises(ValueError, match="finite"):
        HawkesParams(mu_buy=float("nan"), mu_sell=1.0, alpha_self=0.1, alpha_cross=0.0, beta=1.0)
    with pytest.raises(ValueError, match="finite"):
        HawkesParams(mu_buy=float("inf"), mu_sell=1.0, alpha_self=0.1, alpha_cross=0.0, beta=1.0)

    params = HawkesParams(mu_buy=1.0, mu_sell=1.0, alpha_self=5e-7, alpha_cross=2e-7, beta=1e-6)
    proc = BivariateHawkesProcess(params)
    with pytest.raises(ValueError, match="burn_in"):
        proc.simulate(10.0, random.Random(1), burn_in=-1.0)
    with pytest.raises(ValueError, match="horizon"):
        proc.simulate(-1.0, random.Random(1))
    with pytest.raises(ValueError, match="dead_time_s"):
        proc.simulate(10.0, random.Random(1), dead_time_s=-0.01)

    # Small beta * dt precision via expm1 (beta * dt = 1e-17)
    inc = compensator_increments([(0.0, BUY), (1e-11, BUY)], params)
    # Exact: mu_tot * 1e-11 + alpha_sum * 1 * 1e-11 = 2.0000007e-11
    assert abs(float(inc[1]) - 2.0000007e-11) < 1e-24

    with pytest.raises(ValueError, match="non-decreasing"):
        compensator_increments([(1.0, BUY), (0.5, SELL)], params)
    with pytest.raises(ValueError, match="lag"):
        empirical_sign_autocorrelation([(0.1, BUY), (0.2, SELL)], lag=0)

    tracker = OnlineHawkesTracker(params)
    with pytest.raises(ValueError, match="finite"):
        tracker.decay_to(float("nan"))
    with pytest.raises(ValueError, match="aggressor_side"):
        tracker.observe_trade(1.0, 999)
    with pytest.raises(ValueError, match="weight"):
        tracker.observe_trade(1.0, BUY, weight=-1.0)

