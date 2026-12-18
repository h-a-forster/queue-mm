"""Bivariate exponential Hawkes MLE calibration, time-rescaling GOF, and Deribit public REST capture.

Implements exact O(N) recursive log-likelihood and analytical gradients for the
5-parameter bivariate exponential Hawkes process:
    lambda_b(t) = mu_b + alpha_self * R_b(t) + alpha_cross * R_s(t)
    lambda_s(t) = mu_s + alpha_cross * R_b(t) + alpha_self * R_s(t)
where R_j(t) = sum_{t_k^j < t} exp(-beta * (t - t_k^j)).

All optimization and statistical tests use pure NumPy + Python stdlib (zero extra
dependencies beyond numpy).
"""

from __future__ import annotations

import json
import math
import random
import time as time_mod
import urllib.parse
import urllib.request
from dataclasses import dataclass
from typing import Any

import numpy as np

from queue_mm.hawkes import (
    BUY,
    SELL,
    BivariateHawkesProcess,
    HawkesParams,
    empirical_sign_autocorrelation,
)

DERIBIT_API_BASE = "https://www.deribit.com/api/v2/public"
_RHO_MAX = 0.995


@dataclass(frozen=True, slots=True)
class HawkesFitResult:
    """Result of bivariate exponential Hawkes MLE vs rate-matched Poisson null."""

    params: HawkesParams
    log_likelihood: float
    poisson_log_likelihood: float
    lrt_stat: float
    aic_hawkes: float
    aic_poisson: float
    bic_hawkes: float
    bic_poisson: float
    n_events: int
    n_buy: int
    n_sell: int
    horizon_s: float
    grad_norm: float
    converged: bool
    n_iterations: int

    def to_dict(self) -> dict[str, Any]:
        p = self.params
        self_share = (
            p.alpha_self / (p.alpha_self + p.alpha_cross)
            if (p.alpha_self + p.alpha_cross) > 0.0
            else 0.5
        )
        return {
            "mu_buy": p.mu_buy,
            "mu_sell": p.mu_sell,
            "alpha_self": p.alpha_self,
            "alpha_cross": p.alpha_cross,
            "beta": p.beta,
            "branching_ratio_rho": p.branching_ratio,
            "self_excitation_share": self_share,
            "stationary_rate_buy": p.stationary_intensity_buy,
            "stationary_rate_sell": p.stationary_intensity_sell,
            "stationary_rate_total": p.stationary_total_intensity,
            "log_likelihood": self.log_likelihood,
            "poisson_log_likelihood": self.poisson_log_likelihood,
            "delta_log_likelihood": self.log_likelihood - self.poisson_log_likelihood,
            "lrt_stat": self.lrt_stat,
            "aic_hawkes": self.aic_hawkes,
            "aic_poisson": self.aic_poisson,
            "bic_hawkes": self.bic_hawkes,
            "bic_poisson": self.bic_poisson,
            "n_events": self.n_events,
            "n_buy": self.n_buy,
            "n_sell": self.n_sell,
            "horizon_s": self.horizon_s,
            "grad_norm": self.grad_norm,
            "converged": self.converged,
            "n_iterations": self.n_iterations,
        }


def _sigmoid(x: float) -> float:
    if x >= 0.0:
        z = math.exp(-min(x, 60.0))
        return 1.0 / (1.0 + z)
    z = math.exp(max(x, -60.0))
    return z / (1.0 + z)


def _unpack_unconstrained(z: np.ndarray) -> tuple[float, float, float, float, float, float, float]:
    """Map unconstrained R^5 vector z = (u_b, u_s, u_beta, u_rho, u_phi) to stationary params."""
    u_b = float(np.clip(z[0], -18.0, 12.0))
    u_s = float(np.clip(z[1], -18.0, 12.0))
    u_beta = float(np.clip(z[2], -10.0, 10.0))
    u_rho = float(np.clip(z[3], -18.0, 18.0))
    u_phi = float(np.clip(z[4], -18.0, 18.0))

    mu_b = math.exp(u_b)
    mu_s = math.exp(u_s)
    beta = math.exp(u_beta)
    rho = _RHO_MAX * _sigmoid(u_rho)
    phi = _sigmoid(u_phi)
    alpha_s = phi * rho * beta
    alpha_c = (1.0 - phi) * rho * beta
    return mu_b, mu_s, alpha_s, alpha_c, beta, rho, phi


def _pack_unconstrained(params: HawkesParams) -> np.ndarray:
    """Inverse mapping from valid HawkesParams into R^5."""
    rho = min(max(params.branching_ratio, 1e-4), _RHO_MAX - 1e-4)
    a_sum = params.alpha_self + params.alpha_cross
    phi = min(max(params.alpha_self / a_sum if a_sum > 0.0 else 0.75, 1e-4), 1.0 - 1e-4)
    rho_frac = rho / _RHO_MAX
    return np.array(
        [
            math.log(max(params.mu_buy, 1e-7)),
            math.log(max(params.mu_sell, 1e-7)),
            math.log(max(params.beta, 1e-4)),
            math.log(rho_frac / (1.0 - rho_frac)),
            math.log(phi / (1.0 - phi)),
        ],
        dtype=np.float64,
    )


def hawkes_log_likelihood_and_grad(
    times: np.ndarray,
    sides: np.ndarray,
    horizon: float,
    mu_b: float,
    mu_s: float,
    alpha_s: float,
    alpha_c: float,
    beta: float,
) -> tuple[float, np.ndarray]:
    """Exact O(N) recursive log-likelihood and gradient wrt (mu_b, mu_s, alpha_s, alpha_c, beta).

    Parameters
    ----------
    times:
        Non-decreasing 1-D array of event timestamps in [0, horizon].
    sides:
        1-D integer array of signs in {+1 (BUY), -1 (SELL)}.
    horizon:
        Observation horizon T >= times[-1].
    """
    n = int(times.size)
    if n == 0:
        ll = -(mu_b + mu_s) * horizon
        return ll, np.array([-horizon, -horizon, 0.0, 0.0, 0.0], dtype=np.float64)

    # 1. Exact O(N) forward recursion for sum_k log lambda_{s_k}(t_k-) and its partials
    log_sum = 0.0
    g_mub = 0.0
    g_mus = 0.0
    g_as = 0.0
    g_ac = 0.0
    g_beta = 0.0

    r_b = 0.0
    r_s = 0.0
    d_b = 0.0  # -d(r_b)/d(beta)
    d_s = 0.0  # -d(r_s)/d(beta)
    t_prev = 0.0

    times_list = times.tolist()
    sides_list = sides.tolist()
    exp_fn = math.exp
    log_fn = math.log

    for idx in range(n):
        t_k = times_list[idx]
        s_k = sides_list[idx]
        dt = t_k - t_prev
        if dt > 0.0:
            x = beta * dt
            decay = exp_fn(-x) if x < 700.0 else 0.0
            d_b = decay * (d_b + dt * r_b)
            d_s = decay * (d_s + dt * r_s)
            r_b *= decay
            r_s *= decay
        t_prev = t_k

        if s_k == BUY:
            lam = mu_b + alpha_s * r_b + alpha_c * r_s
            if lam <= 1e-300:
                return -1e300, np.zeros(5, dtype=np.float64)
            inv_lam = 1.0 / lam
            log_sum += log_fn(lam)
            g_mub += inv_lam
            g_as += r_b * inv_lam
            g_ac += r_s * inv_lam
            g_beta -= (alpha_s * d_b + alpha_c * d_s) * inv_lam
            r_b += 1.0
        else:
            lam = mu_s + alpha_c * r_b + alpha_s * r_s
            if lam <= 1e-300:
                return -1e300, np.zeros(5, dtype=np.float64)
            inv_lam = 1.0 / lam
            log_sum += log_fn(lam)
            g_mus += inv_lam
            g_as += r_s * inv_lam
            g_ac += r_b * inv_lam
            g_beta -= (alpha_c * d_b + alpha_s * d_s) * inv_lam
            r_s += 1.0

    # 2. Exact closed-form compensator integral Lambda(T) and its partials (vectorized)
    tau = np.maximum(0.0, horizon - times)
    x_arr = beta * tau
    # g_k = (1 - exp(-x)) / beta = tau * (-expm1(-x) / x)
    small = x_arr < 1e-5
    safe_x = np.where(small, 1.0, x_arr)
    expm1_neg = np.expm1(-safe_x)
    exp_neg = np.exp(-safe_x)

    # Integral kernel factor (1 - exp(-beta * tau)) / beta
    g_terms = np.where(
        small,
        tau * (1.0 - 0.5 * x_arr + (x_arr * x_arr) / 6.0),
        -expm1_neg / beta,
    )
    # Derivative d/dbeta [(1 - exp(-beta * tau)) / beta] = (x*exp(-x) - (1 - exp(-x))) / beta^2
    dg_terms = np.where(
        small,
        (tau * tau) * (-0.5 + x_arr / 3.0 - (x_arr * x_arr) / 8.0),
        (safe_x * exp_neg + expm1_neg) / (beta * beta),
    )

    g_tot = float(np.sum(g_terms))
    dg_tot = float(np.sum(dg_terms))
    a_sum = alpha_s + alpha_c

    comp_int = (mu_b + mu_s) * horizon + a_sum * g_tot
    ll = log_sum - comp_int

    grad = np.array(
        [
            g_mub - horizon,
            g_mus - horizon,
            g_as - g_tot,
            g_ac - g_tot,
            g_beta - a_sum * dg_tot,
        ],
        dtype=np.float64,
    )
    return ll, grad


def hawkes_log_likelihood(
    events: list[tuple[float, int]],
    horizon: float,
    params: HawkesParams,
) -> float:
    """Exact O(N) bivariate Hawkes log-likelihood for ``events`` on ``[0, horizon]``."""
    times = np.fromiter((t for t, _ in events), dtype=np.float64, count=len(events))
    sides = np.fromiter((s for _, s in events), dtype=np.int8, count=len(events))
    ll, _ = hawkes_log_likelihood_and_grad(
        times,
        sides,
        horizon,
        params.mu_buy,
        params.mu_sell,
        params.alpha_self,
        params.alpha_cross,
        params.beta,
    )
    return ll


def poisson_log_likelihood(n_buy: int, n_sell: int, horizon: float) -> float:
    """Exact maximized log-likelihood of a bivariate homogeneous Poisson process."""
    if horizon <= 0.0:
        raise ValueError("horizon must be positive.")
    ll = 0.0
    if n_buy > 0:
        ll += n_buy * math.log(n_buy / horizon) - n_buy
    if n_sell > 0:
        ll += n_sell * math.log(n_sell / horizon) - n_sell
    return ll


def _bfgs_minimize(
    obj_and_grad: Any,
    z0: np.ndarray,
    *,
    max_iter: int = 200,
    gtol: float = 1e-6,
) -> tuple[np.ndarray, float, np.ndarray, bool, int]:
    """Damped BFGS optimizer with Armijo backtracking line search in pure NumPy."""
    dim = z0.size
    z = z0.astype(np.float64).copy()
    f, g = obj_and_grad(z)
    h_inv = np.eye(dim, dtype=np.float64)
    converged = False
    n_iter = 0
    for step_idx in range(1, max_iter + 1):
        n_iter = step_idx
        gnorm = float(np.linalg.norm(g, ord=np.inf))
        if gnorm < gtol:
            converged = True
            break

        p = -h_inv @ g
        directional = float(np.dot(g, p))
        if not math.isfinite(directional) or directional >= 0.0:
            # Reset inverse Hessian if numerical drift breaks descent direction
            h_inv = np.eye(dim, dtype=np.float64)
            p = -g
            directional = float(np.dot(g, p))
            if directional >= 0.0:
                break

        # Cap extreme step norms to keep exp/sigmoid transforms well-conditioned
        p_norm = float(np.linalg.norm(p))
        if p_norm > 4.0:
            p = p * (4.0 / p_norm)
            directional = float(np.dot(g, p))

        # Armijo backtracking line search
        step = 1.0
        c1 = 1e-4
        accepted = False
        z_next = z
        f_next = f
        g_next = g
        for _ in range(30):
            cand = z + step * p
            f_c, g_c = obj_and_grad(cand)
            if math.isfinite(f_c) and f_c <= f + c1 * step * directional:
                z_next, f_next, g_next = cand, f_c, g_c
                accepted = True
                break
            step *= 0.5

        if not accepted:
            break

        s_vec = z_next - z
        y_vec = g_next - g
        sy = float(np.dot(s_vec, y_vec))
        f_drop = abs(f - f_next)
        z, f, g = z_next, f_next, g_next

        if sy > 1e-12:
            rho_b = 1.0 / sy
            eye = np.eye(dim, dtype=np.float64)
            v = eye - rho_b * np.outer(s_vec, y_vec)
            h_inv = v @ h_inv @ v.T + rho_b * np.outer(s_vec, s_vec)

        if f_drop < 1e-11 * (1.0 + abs(f)) and float(np.linalg.norm(s_vec)) < 1e-7:
            converged = True
            break

    return z, f, g, converged, n_iter


def fit_bivariate_hawkes_mle(
    events: list[tuple[float, int]],
    horizon: float,
    *,
    beta_grid: tuple[float, ...] = (0.5, 2.0, 8.0, 30.0),
    rho_grid: tuple[float, ...] = (0.35, 0.72),
    max_iter: int = 200,
) -> HawkesFitResult:
    """Fit bivariate exponential Hawkes MLE via multi-start analytical-gradient BFGS."""
    if horizon <= 0.0:
        raise ValueError("horizon must be positive.")
    if len(events) < 5:
        raise ValueError(f"Need at least 5 events to fit Hawkes MLE, got {len(events)}.")

    # Sort safely without altering strictly ordered input
    ordered = sorted(events, key=lambda x: x[0])
    times = np.fromiter((t for t, _ in ordered), dtype=np.float64, count=len(ordered))
    sides = np.fromiter((s for _, s in ordered), dtype=np.int8, count=len(ordered))
    if float(times[0]) < -1e-12 or float(times[-1]) > horizon + 1e-9:
        raise ValueError(
            f"Event timestamps [{times[0]:.4f}, {times[-1]:.4f}] outside [0, {horizon:.4f}]."
        )
    times = np.clip(times, 0.0, horizon)

    n_events = int(times.size)
    n_buy = int(np.sum(sides == BUY))
    n_sell = n_events - n_buy
    rate_b = max(n_buy / horizon, 1e-4)
    rate_s = max(n_sell / horizon, 1e-4)
    ll_pois = poisson_log_likelihood(n_buy, n_sell, horizon)

    def _neg_ll_and_grad_z(z: np.ndarray) -> tuple[float, np.ndarray]:
        mu_b, mu_s, alpha_s, alpha_c, beta, rho, phi = _unpack_unconstrained(z)
        ll, g_theta = hawkes_log_likelihood_and_grad(
            times, sides, horizon, mu_b, mu_s, alpha_s, alpha_c, beta
        )
        if not math.isfinite(ll):
            return 1e300, np.zeros(5, dtype=np.float64)

        g_mub, g_mus, g_as, g_ac, g_beta = g_theta
        # Exact chain rule wrt unconstrained coordinates z = (u_b, u_s, u_beta, u_rho, u_phi)
        du_b = g_mub * mu_b
        du_s = g_mus * mu_s
        du_beta = (g_beta + g_as * phi * rho + g_ac * (1.0 - phi) * rho) * beta
        du_rho = (g_as * phi + g_ac * (1.0 - phi)) * beta * rho * (1.0 - rho / _RHO_MAX)
        du_phi = (g_as - g_ac) * rho * beta * phi * (1.0 - phi)

        grad_z = -np.array([du_b, du_s, du_beta, du_rho, du_phi], dtype=np.float64)
        return -ll, grad_z

    best_ll = -math.inf
    best_z = np.zeros(5, dtype=np.float64)
    best_grad = np.zeros(5, dtype=np.float64)
    best_conv = False
    best_iter = 0

    for beta0 in beta_grid:
        for rho0 in rho_grid:
            phi0 = 0.80
            p0 = HawkesParams(
                mu_buy=max(1e-4, rate_b * (1.0 - rho0)),
                mu_sell=max(1e-4, rate_s * (1.0 - rho0)),
                alpha_self=phi0 * rho0 * beta0,
                alpha_cross=(1.0 - phi0) * rho0 * beta0,
                beta=beta0,
            )
            z0 = _pack_unconstrained(p0)
            z_hat, f_hat, g_hat, conv, n_it = _bfgs_minimize(
                _neg_ll_and_grad_z, z0, max_iter=max_iter
            )
            ll_hat = -f_hat
            if ll_hat > best_ll:
                best_ll = ll_hat
                best_z = z_hat
                best_grad = g_hat
                best_conv = conv
                best_iter = n_it

    mu_b, mu_s, alpha_s, alpha_c, beta, _rho, _phi = _unpack_unconstrained(best_z)
    fitted = HawkesParams(
        mu_buy=mu_b,
        mu_sell=mu_s,
        alpha_self=alpha_s,
        alpha_cross=alpha_c,
        beta=beta,
    )

    k_hawkes = 5
    k_poisson = 2
    lrt = max(0.0, 2.0 * (best_ll - ll_pois))
    log_n = math.log(n_events)
    return HawkesFitResult(
        params=fitted,
        log_likelihood=best_ll,
        poisson_log_likelihood=ll_pois,
        lrt_stat=lrt,
        aic_hawkes=2.0 * k_hawkes - 2.0 * best_ll,
        aic_poisson=2.0 * k_poisson - 2.0 * ll_pois,
        bic_hawkes=k_hawkes * log_n - 2.0 * best_ll,
        bic_poisson=k_poisson * log_n - 2.0 * ll_pois,
        n_events=n_events,
        n_buy=n_buy,
        n_sell=n_sell,
        horizon_s=horizon,
        grad_norm=float(np.linalg.norm(best_grad, ord=np.inf)),
        converged=best_conv,
        n_iterations=best_iter,
    )


def bivariate_compensator_increments(
    events: list[tuple[float, int]],
    params: HawkesParams,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact total, buy-side, and sell-side time-rescaled compensator increments.

    Under the true model starting from zero history, all three arrays are exact i.i.d. Exp(1).
    """
    if not events:
        empty = np.empty(0, dtype=np.float64)
        return empty, empty, empty

    mu_b = params.mu_buy
    mu_s = params.mu_sell
    a_s = params.alpha_self
    a_c = params.alpha_cross
    beta = params.beta

    inc_tot = np.empty(len(events), dtype=np.float64)
    inc_buy: list[float] = []
    inc_sell: list[float] = []

    acc_b = 0.0
    acc_s = 0.0
    r_b = 0.0
    r_s = 0.0
    t_prev = 0.0

    for idx, (t_k, side) in enumerate(events):
        dt = t_k - t_prev
        if dt > 0.0:
            decay = math.exp(-beta * dt) if beta * dt < 700.0 else 0.0
            factor = -math.expm1(-beta * dt) / beta if beta * dt < 700.0 else 1.0 / beta
            db = mu_b * dt + (a_s * r_b + a_c * r_s) * factor
            ds = mu_s * dt + (a_c * r_b + a_s * r_s) * factor
            r_b *= decay
            r_s *= decay
        else:
            db = 0.0
            ds = 0.0

        inc_tot[idx] = db + ds
        acc_b += db
        acc_s += ds

        if side == BUY:
            inc_buy.append(acc_b)
            acc_b = 0.0
            r_b += 1.0
        else:
            inc_sell.append(acc_s)
            acc_s = 0.0
            r_s += 1.0
        t_prev = t_k

    return inc_tot, np.array(inc_buy, dtype=np.float64), np.array(inc_sell, dtype=np.float64)


def ks_test_exp1(samples: np.ndarray) -> tuple[float, float]:
    """One-sample Kolmogorov-Smirnov test against Exp(1) returning ``(D_stat, p_value)``.

    Uses Stephens's finite-sample correction on the exact Kolmogorov survival series.
    """
    n = int(samples.size)
    if n == 0:
        return 0.0, 1.0
    x = np.sort(np.maximum(0.0, samples))
    cdf = 1.0 - np.exp(-x)
    i = np.arange(1, n + 1, dtype=np.float64)
    d_plus = float(np.max(i / n - cdf))
    d_minus = float(np.max(cdf - (i - 1.0) / n))
    d_stat = max(d_plus, d_minus)

    sqrt_n = math.sqrt(n)
    lam = (sqrt_n + 0.12 + 0.11 / sqrt_n) * d_stat
    if lam <= 0.05:
        return d_stat, 1.0
    if lam >= 6.0:
        return d_stat, 0.0
    p_val = 0.0
    for k in range(1, 101):
        term = math.exp(-2.0 * (k * k) * (lam * lam))
        p_val += term if (k % 2 == 1) else -term
        if term < 1e-15:
            break
    p_val = min(1.0, max(0.0, 2.0 * p_val))
    return d_stat, p_val


def fano_factor(event_times: list[float] | np.ndarray, horizon: float, bin_width_s: float) -> float:
    """Count overdispersion Var(N_bin) / E[N_bin] across non-overlapping bins of width ``bin_width_s``."""
    n_bins = int(math.floor(horizon / bin_width_s))
    if n_bins < 2:
        return 1.0
    bins = np.arange(0.0, (n_bins + 1) * bin_width_s, bin_width_s, dtype=np.float64)
    counts, _ = np.histogram(event_times, bins=bins)
    mean_c = float(np.mean(counts))
    if mean_c <= 0.0:
        return 1.0
    return float(np.var(counts, ddof=1) / mean_c)


def evaluate_goodness_of_fit(
    events: list[tuple[float, int]],
    horizon: float,
    fit: HawkesFitResult,
    *,
    acf_lags: tuple[int, ...] = (1, 2, 3, 5, 10),
    fano_bins_s: tuple[float, ...] = (1.0, 5.0, 10.0, 30.0),
    mc_replications: int = 40,
    seed: int = 20261218,
) -> dict[str, Any]:
    """Compare empirical tape against fitted bivariate Hawkes and rate-matched Poisson null."""
    # 1. Time-rescaling theorem KS tests (fitted Hawkes vs Poisson null)
    tot_h, buy_h, sell_h = bivariate_compensator_increments(events, fit.params)
    ks_h_tot = ks_test_exp1(tot_h)
    ks_h_buy = ks_test_exp1(buy_h)
    ks_h_sell = ks_test_exp1(sell_h)

    pois_params = HawkesParams(
        mu_buy=max(fit.n_buy / horizon, 1e-6),
        mu_sell=max(fit.n_sell / horizon, 1e-6),
        alpha_self=0.0,
        alpha_cross=0.0,
        beta=1.0,
    )
    tot_p, buy_p, sell_p = bivariate_compensator_increments(events, pois_params)
    ks_p_tot = ks_test_exp1(tot_p)
    ks_p_buy = ks_test_exp1(buy_p)
    ks_p_sell = ks_test_exp1(sell_p)

    # Compact QQ-plot quantiles (49 evenly spaced probability levels) for visualization
    q_grid = np.linspace(0.02, 0.98, 49)
    exp1_q = (-np.log(1.0 - q_grid)).tolist()
    hawkes_q = np.quantile(tot_h, q_grid).tolist() if tot_h.size > 0 else []
    poisson_q = np.quantile(tot_p, q_grid).tolist() if tot_p.size > 0 else []

    # 2. Empirical ACF & Fano
    emp_times = [t for t, _ in events]
    emp_acf = {str(lag): empirical_sign_autocorrelation(events, lag=lag) for lag in acf_lags}
    emp_fano = {str(bw): fano_factor(emp_times, horizon, bw) for bw in fano_bins_s}

    # 3. Monte Carlo envelopes for Fitted Hawkes and Matched-Rate Poisson
    rng_h = random.Random(seed)
    rng_p = random.Random(seed + 10_000)
    proc_h = BivariateHawkesProcess(fit.params)
    proc_p = BivariateHawkesProcess(pois_params)

    h_acf_samples: dict[int, list[float]] = {lag: [] for lag in acf_lags}
    p_acf_samples: dict[int, list[float]] = {lag: [] for lag in acf_lags}
    h_fano_samples: dict[float, list[float]] = {bw: [] for bw in fano_bins_s}
    p_fano_samples: dict[float, list[float]] = {bw: [] for bw in fano_bins_s}

    for _ in range(mc_replications):
        sim_h = proc_h.simulate(horizon, rng_h, burn_in=20.0)
        sim_p = proc_p.simulate(horizon, rng_p, burn_in=0.0)
        th = [t for t, _ in sim_h]
        tp = [t for t, _ in sim_p]
        for lag in acf_lags:
            h_acf_samples[lag].append(empirical_sign_autocorrelation(sim_h, lag=lag))
            p_acf_samples[lag].append(empirical_sign_autocorrelation(sim_p, lag=lag))
        for bw in fano_bins_s:
            h_fano_samples[bw].append(fano_factor(th, horizon, bw))
            p_fano_samples[bw].append(fano_factor(tp, horizon, bw))

    def _summ(vals: list[float]) -> dict[str, float]:
        arr = np.array(vals, dtype=np.float64)
        mean = float(np.mean(arr))
        sd = float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0
        return {
            "mean": mean,
            "sd": sd,
            "p05": float(np.percentile(arr, 5)),
            "p95": float(np.percentile(arr, 95)),
        }

    return {
        "time_rescaling": {
            "hawkes": {
                "total": {
                    "ks_stat": ks_h_tot[0],
                    "p_value": ks_h_tot[1],
                    "mean": float(np.mean(tot_h)),
                    "std": float(np.std(tot_h, ddof=1)),
                },
                "buy": {"ks_stat": ks_h_buy[0], "p_value": ks_h_buy[1], "mean": float(np.mean(buy_h))},
                "sell": {"ks_stat": ks_h_sell[0], "p_value": ks_h_sell[1], "mean": float(np.mean(sell_h))},
            },
            "poisson": {
                "total": {
                    "ks_stat": ks_p_tot[0],
                    "p_value": ks_p_tot[1],
                    "mean": float(np.mean(tot_p)),
                    "std": float(np.std(tot_p, ddof=1)),
                },
                "buy": {"ks_stat": ks_p_buy[0], "p_value": ks_p_buy[1], "mean": float(np.mean(buy_p))},
                "sell": {"ks_stat": ks_p_sell[0], "p_value": ks_p_sell[1], "mean": float(np.mean(sell_p))},
            },
            "qq_exp1": {
                "probs": q_grid.tolist(),
                "theoretical_exp1": exp1_q,
                "hawkes_empirical": hawkes_q,
                "poisson_empirical": poisson_q,
            },
        },
        "sign_acf": {
            "lags": list(acf_lags),
            "empirical": emp_acf,
            "hawkes_mc": {str(lag): _summ(h_acf_samples[lag]) for lag in acf_lags},
            "poisson_mc": {str(lag): _summ(p_acf_samples[lag]) for lag in acf_lags},
        },
        "fano_factor": {
            "bin_widths_s": list(fano_bins_s),
            "empirical": emp_fano,
            "hawkes_mc": {str(bw): _summ(h_fano_samples[bw]) for bw in fano_bins_s},
            "poisson_mc": {str(bw): _summ(p_fano_samples[bw]) for bw in fano_bins_s},
        },
        "mc_replications": mc_replications,
    }


# ----------------------------------------------------------------------
# Free Public Deribit REST Market Data Capture (BTC-PERPETUAL)
# ----------------------------------------------------------------------
def _deribit_get(endpoint: str, params: dict[str, Any], timeout: float = 15.0) -> dict[str, Any]:
    query = urllib.parse.urlencode(params)
    url = f"{DERIBIT_API_BASE}/{endpoint}?{query}"
    req = urllib.request.Request(url, headers={"User-Agent": "queue-mm-research/0.1"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
    if "result" not in payload:
        raise RuntimeError(f"Unexpected Deribit response from {endpoint}: {payload}")
    return payload["result"]


def fetch_deribit_order_book(
    instrument: str = "BTC-PERPETUAL",
    depth: int = 5,
    timeout: float = 15.0,
) -> dict[str, Any]:
    """Fetch a live public L2 top-N order book snapshot from Deribit."""
    res = _deribit_get(
        "get_order_book",
        {"instrument_name": instrument, "depth": int(depth)},
        timeout=timeout,
    )
    bids = [[float(p), float(q)] for p, q in res.get("bids", [])[:depth]]
    asks = [[float(p), float(q)] for p, q in res.get("asks", [])[:depth]]
    best_bid = float(res["best_bid_price"])
    best_ask = float(res["best_ask_price"])
    bid_top = float(res["best_bid_amount"])
    ask_top = float(res["best_ask_amount"])
    obi = (bid_top - ask_top) / (bid_top + ask_top) if (bid_top + ask_top) > 0.0 else 0.0
    return {
        "instrument_name": instrument,
        "timestamp_ms": int(res["timestamp"]),
        "best_bid_price": best_bid,
        "best_ask_price": best_ask,
        "spread_usd": best_ask - best_bid,
        "mid_price": 0.5 * (best_bid + best_ask),
        "best_bid_amount_usd": bid_top,
        "best_ask_amount_usd": ask_top,
        "top_obi": obi,
        "mark_price": float(res.get("mark_price", 0.0)),
        "index_price": float(res.get("index_price", 0.0)),
        "bids": bids,
        "asks": asks,
    }


def coalesce_same_side_events(
    events: list[tuple[float, int]],
    window_s: float,
) -> list[tuple[float, int]]:
    """Coalesce same-side aggressive events arriving within ``window_s`` into a single wave.

    On real matching engines (e.g., Deribit nanosecond timestamps), split child sweeps and
    sub-millisecond colocation bursts create ultra-fast dt < 1 ms clusters that lie below a
    maker's cancel/replace reaction latency. Coalescing same-side arrivals within ``window_s``
    (e.g., 5 ms matching baseline maker latency) isolates actionable order-flow waves without
    discarding cross-side interactions.
    """
    if window_s <= 0.0 or not events:
        return list(events)
    out: list[tuple[float, int]] = []
    for t_ev, side in events:
        if out and side == out[-1][1] and (t_ev - out[-1][0]) < window_s:
            continue
        out.append((t_ev, side))
    return out


def aggregate_deribit_trades(
    raw_trades: list[dict[str, Any]],
) -> tuple[list[tuple[float, int]], list[float], float, dict[str, Any]]:
    """Aggregate raw Deribit trade fills into exact aggressive market-order arrival events.

    A single aggressive order sweeping multiple passive orders shares the exact nanosecond
    ``starbase_timestamp`` (or millisecond ``timestamp`` fallback) and ``direction``.
    Aggregating by ``(ts_ns, direction)`` recovers the exact matching-engine aggressive order
    arrival point process without simultaneous-fill dt=0 spikes.
    """
    if not raw_trades:
        raise ValueError("Cannot aggregate an empty trade list.")

    # Deduplicate by trade_seq and sort chronologically
    dedup = {int(t["trade_seq"]): t for t in raw_trades}
    ordered = sorted(
        dedup.values(),
        key=lambda t: (
            int(t.get("starbase_timestamp") or int(t["timestamp"]) * 1_000_000),
            int(t["trade_seq"]),
        ),
    )

    # Group fills belonging to the exact same matching-engine aggressive order
    grouped: list[tuple[int, int, float, float, int]] = []
    for tr in ordered:
        ts_ns = int(tr.get("starbase_timestamp") or int(tr["timestamp"]) * 1_000_000)
        side = BUY if tr["direction"] == "buy" else SELL
        amt = float(tr["amount"])
        price = float(tr["price"])
        if grouped and grouped[-1][0] == ts_ns and grouped[-1][1] == side:
            prev_ts, prev_side, prev_amt, prev_vwap_num, prev_cnt = grouped[-1]
            grouped[-1] = (prev_ts, prev_side, prev_amt + amt, prev_vwap_num + price * amt, prev_cnt + 1)
        else:
            grouped.append((ts_ns, side, amt, price * amt, 1))

    t0_ns = grouped[0][0]
    t_end_ns = grouped[-1][0]
    horizon_s = max(1e-3, (t_end_ns - t0_ns) * 1e-9)

    events: list[tuple[float, int]] = []
    sizes_usd: list[float] = []
    last_t = -1.0
    for ts_ns, side, amt, _vwap_num, _cnt in grouped:
        t_rel = (ts_ns - t0_ns) * 1e-9
        # Preserve strict chronological monotonicity if opposite sides share the exact ns
        if t_rel <= last_t:
            t_rel = last_t + 1e-9
        events.append((t_rel, side))
        sizes_usd.append(amt)
        last_t = t_rel

    horizon_s = max(horizon_s, events[-1][0] + 1e-6)
    prices = [float(t["price"]) for t in ordered]
    fills_per_order = [g[4] for g in grouped]
    meta = {
        "raw_trade_prints": len(ordered),
        "aggregated_aggressive_orders": len(events),
        "mean_fills_per_order": float(np.mean(fills_per_order)),
        "max_fills_per_order": int(max(fills_per_order)),
        "start_timestamp_ms": int(ordered[0]["timestamp"]),
        "end_timestamp_ms": int(ordered[-1]["timestamp"]),
        "horizon_s": horizon_s,
        "price_open": prices[0],
        "price_close": prices[-1],
        "price_low": min(prices),
        "price_high": max(prices),
        "total_notional_usd": float(sum(sizes_usd)),
        "mean_order_size_usd": float(np.mean(sizes_usd)),
        "median_order_size_usd": float(np.median(sizes_usd)),
        "p95_order_size_usd": float(np.percentile(sizes_usd, 95)),
    }
    return events, sizes_usd, horizon_s, meta


def capture_deribit_btc_perp_window(
    *,
    instrument: str = "BTC-PERPETUAL",
    window_s: float = 300.0,
    min_orders: int = 1000,
    max_window_s: float = 1800.0,
    book_depth: int = 5,
    timeout: float = 15.0,
) -> dict[str, Any]:
    """Capture a bounded real public Deribit trade tape + L2 top-5 book snapshot."""
    book_start = fetch_deribit_order_book(instrument=instrument, depth=book_depth, timeout=timeout)
    end_ms = int(time_mod.time() * 1000)

    cur_window_s = float(window_s)
    raw_trades: list[dict[str, Any]] = []
    while True:
        start_ms = end_ms - int(cur_window_s * 1000)
        collected: list[dict[str, Any]] = []
        cursor_ms = start_ms
        seen_seqs: set[int] = set()

        for _ in range(40):
            res = _deribit_get(
                "get_last_trades_by_instrument_and_time",
                {
                    "instrument_name": instrument,
                    "start_timestamp": cursor_ms,
                    "end_timestamp": end_ms,
                    "count": 1000,
                    "sorting": "asc",
                },
                timeout=timeout,
            )
            batch = res.get("trades", [])
            if not batch:
                break
            added = 0
            for tr in batch:
                seq = int(tr["trade_seq"])
                if seq not in seen_seqs:
                    seen_seqs.add(seq)
                    collected.append(tr)
                    added += 1
            if not res.get("has_more", False) or added == 0:
                break
            next_cursor = int(batch[-1]["timestamp"])
            if next_cursor < cursor_ms:
                break
            cursor_ms = next_cursor
            if len(collected) >= 25_000:
                break

        raw_trades = collected
        if raw_trades:
            events_tmp, _, _, _ = aggregate_deribit_trades(raw_trades)
            if len(events_tmp) >= min_orders or cur_window_s >= max_window_s:
                break
        if cur_window_s >= max_window_s:
            break
        cur_window_s = min(max_window_s, cur_window_s * 2.0)

    book_end = fetch_deribit_order_book(instrument=instrument, depth=book_depth, timeout=timeout)
    events, sizes_usd, horizon_s, tape_meta = aggregate_deribit_trades(raw_trades)

    return {
        "instrument": instrument,
        "requested_window_s": window_s,
        "effective_window_s": cur_window_s,
        "tape_summary": tape_meta,
        "order_book_start": book_start,
        "order_book_end": book_end,
        "events": events,
        "sizes_usd": sizes_usd,
        "horizon_s": horizon_s,
    }
