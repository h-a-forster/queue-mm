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
_Z_LO = np.array([-18.0, -18.0, -10.0, -18.0, -18.0], dtype=np.float64)
_Z_HI = np.array([12.0, 12.0, 10.0, 18.0, 18.0], dtype=np.float64)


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


def _unpack_unconstrained(
    z: np.ndarray,
    *,
    z_lo: np.ndarray = _Z_LO,
    z_hi: np.ndarray = _Z_HI,
) -> tuple[float, float, float, float, float, float, float]:
    """Map unconstrained R^5 vector z = (u_b, u_s, u_beta, u_rho, u_phi) to stationary params."""
    zc = np.clip(z, z_lo, z_hi)
    u_b = float(zc[0])
    u_s = float(zc[1])
    u_beta = float(zc[2])
    u_rho = float(zc[3])
    u_phi = float(zc[4])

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


def _seg_integral_and_grad(
    t_a: float,
    t_b: float,
    t_ref: float,
    r_b_ref: float,
    r_s_ref: float,
    d_b_ref: float,
    d_s_ref: float,
    beta: float,
) -> tuple[float, float, float, float, float]:
    """Exact integral of (1, R_b(u), R_s(u)) and their d/dbeta over [t_a, t_b] given state at t_ref <= t_a."""
    if t_b <= t_a:
        return 0.0, 0.0, 0.0, 0.0, 0.0
    dt0 = t_a - t_ref
    dt = t_b - t_a
    if dt0 > 0.0:
        x0 = beta * dt0
        dec0 = math.exp(-x0) if x0 < 700.0 else 0.0
        db0 = dec0 * (d_b_ref + dt0 * r_b_ref)
        ds0 = dec0 * (d_s_ref + dt0 * r_s_ref)
        rb0 = dec0 * r_b_ref
        rs0 = dec0 * r_s_ref
    else:
        rb0, rs0, db0, ds0 = r_b_ref, r_s_ref, d_b_ref, d_s_ref

    x = beta * dt
    if x < 1e-5:
        g = dt * (1.0 - 0.5 * x + (x * x) / 6.0)
        dg = (dt * dt) * (-0.5 + x / 3.0 - (x * x) / 8.0)
    elif x < 700.0:
        em1 = math.expm1(-x)
        ex = math.exp(-x)
        g = -em1 / beta
        dg = (x * ex + em1) / (beta * beta)
    else:
        g = 1.0 / beta
        dg = -1.0 / (beta * beta)

    return dt, rb0 * g, rs0 * g, -db0 * g + rb0 * dg, -ds0 * g + rs0 * dg


def hawkes_log_likelihood_and_grad(
    times: np.ndarray,
    sides: np.ndarray,
    horizon: float,
    mu_b: float,
    mu_s: float,
    alpha_s: float,
    alpha_c: float,
    beta: float,
    *,
    dead_time_s: float = 0.0,
) -> tuple[float, np.ndarray]:
    """Exact O(N) recursive log-likelihood and gradient wrt (mu_b, mu_s, alpha_s, alpha_c, beta).

    Strictly predictable left-limit intensity: simultaneous timestamps (``dt == 0``) evaluate
    against ``t_j < t_k`` only (invariant to tie-ordering). When ``dead_time_s > 0``, computes
    the exact Type-I per-side refractory dead-time-adjusted likelihood by integrating each
    side's intensity strictly over its active non-refractory intervals.

    Parameters
    ----------
    times:
        Non-decreasing 1-D array of event timestamps in [0, horizon].
    sides:
        1-D integer array of signs in {+1 (BUY), -1 (SELL)}.
    horizon:
        Observation horizon T >= times[-1].
    dead_time_s:
        Optional per-side Type-I refractory dead time (in seconds) matching same-side wave
        coalescence. Default 0.0 (standard un-censored bivariate Hawkes process).
    """
    if dead_time_s < 0.0 or not math.isfinite(dead_time_s):
        raise ValueError(f"dead_time_s must be finite and >= 0, got {dead_time_s}")
    n = int(times.size)
    if n == 0:
        ll = -(mu_b + mu_s) * horizon
        return ll, np.array([-horizon, -horizon, 0.0, 0.0, 0.0], dtype=np.float64)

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
    pend_b = 0.0
    pend_s = 0.0
    t_prev = 0.0
    ready_b = 0.0
    ready_s = 0.0
    comp_dt = 0.0

    times_list = times.tolist()
    sides_list = sides.tolist()
    exp_fn = math.exp
    log_fn = math.log
    use_dt = dead_time_s > 0.0

    for idx in range(n):
        t_k = times_list[idx]
        s_k = sides_list[idx]
        dt = t_k - t_prev
        if dt > 0.0:
            # Flush pending jumps from t_prev (strictly t_j < t_k) before advancing to t_k
            r_b += pend_b
            r_s += pend_s
            pend_b = 0.0
            pend_s = 0.0

            if use_dt:
                dt_b, irb_b, irs_b, dirb_b, dirs_b = _seg_integral_and_grad(
                    max(t_prev, ready_b), t_k, t_prev, r_b, r_s, d_b, d_s, beta
                )
                dt_s, irb_s, irs_s, dirb_s, dirs_s = _seg_integral_and_grad(
                    max(t_prev, ready_s), t_k, t_prev, r_b, r_s, d_b, d_s, beta
                )
                comp_dt += (
                    mu_b * dt_b
                    + alpha_s * irb_b
                    + alpha_c * irs_b
                    + mu_s * dt_s
                    + alpha_c * irb_s
                    + alpha_s * irs_s
                )
                g_mub -= dt_b
                g_mus -= dt_s
                g_as -= irb_b + irs_s
                g_ac -= irs_b + irb_s
                g_beta -= (
                    alpha_s * dirb_b + alpha_c * dirs_b + alpha_c * dirb_s + alpha_s * dirs_s
                )

            x = beta * dt
            decay = exp_fn(-x) if x < 700.0 else 0.0
            d_b = decay * (d_b + dt * r_b)
            d_s = decay * (d_s + dt * r_s)
            r_b *= decay
            r_s *= decay
            t_prev = t_k

        if s_k == BUY:
            if use_dt and t_k < ready_b - 1e-12:
                return -math.inf, np.zeros(5, dtype=np.float64)
            lam = mu_b + alpha_s * r_b + alpha_c * r_s
            if lam <= 1e-300:
                return -1e300, np.zeros(5, dtype=np.float64)
            inv_lam = 1.0 / lam
            log_sum += log_fn(lam)
            g_mub += inv_lam
            g_as += r_b * inv_lam
            g_ac += r_s * inv_lam
            g_beta -= (alpha_s * d_b + alpha_c * d_s) * inv_lam
            pend_b += 1.0
            if use_dt:
                ready_b = max(ready_b, t_k + dead_time_s)
        else:
            if use_dt and t_k < ready_s - 1e-12:
                return -math.inf, np.zeros(5, dtype=np.float64)
            lam = mu_s + alpha_c * r_b + alpha_s * r_s
            if lam <= 1e-300:
                return -1e300, np.zeros(5, dtype=np.float64)
            inv_lam = 1.0 / lam
            log_sum += log_fn(lam)
            g_mus += inv_lam
            g_as += r_s * inv_lam
            g_ac += r_b * inv_lam
            g_beta -= (alpha_c * d_b + alpha_s * d_s) * inv_lam
            pend_s += 1.0
            if use_dt:
                ready_s = max(ready_s, t_k + dead_time_s)

    if use_dt:
        r_b += pend_b
        r_s += pend_s
        if horizon > t_prev:
            dt_b, irb_b, irs_b, dirb_b, dirs_b = _seg_integral_and_grad(
                max(t_prev, ready_b), horizon, t_prev, r_b, r_s, d_b, d_s, beta
            )
            dt_s, irb_s, irs_s, dirb_s, dirs_s = _seg_integral_and_grad(
                max(t_prev, ready_s), horizon, t_prev, r_b, r_s, d_b, d_s, beta
            )
            comp_dt += (
                mu_b * dt_b
                + alpha_s * irb_b
                + alpha_c * irs_b
                + mu_s * dt_s
                + alpha_c * irb_s
                + alpha_s * irs_s
            )
            g_mub -= dt_b
            g_mus -= dt_s
            g_as -= irb_b + irs_s
            g_ac -= irs_b + irb_s
            g_beta -= alpha_s * dirb_b + alpha_c * dirs_b + alpha_c * dirb_s + alpha_s * dirs_s
        return log_sum - comp_dt, np.array([g_mub, g_mus, g_as, g_ac, g_beta], dtype=np.float64)

    # 2. Exact closed-form compensator integral Lambda(T) and its partials (vectorized, dead_time_s == 0)
    tau = np.maximum(0.0, horizon - times)
    x_arr = beta * tau
    small = x_arr < 1e-5
    safe_x = np.where(small, 1.0, x_arr)
    expm1_neg = np.expm1(-safe_x)
    exp_neg = np.exp(-safe_x)

    g_terms = np.where(
        small,
        tau * (1.0 - 0.5 * x_arr + (x_arr * x_arr) / 6.0),
        -expm1_neg / beta,
    )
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
    *,
    dead_time_s: float = 0.0,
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
        dead_time_s=dead_time_s,
    )
    return ll


def active_observation_durations(
    events: list[tuple[float, int]],
    horizon: float,
    dead_time_s: float = 0.0,
) -> tuple[float, float]:
    """Total active (non-refractory) observation durations ``(T_buy, T_sell)`` on ``[0, horizon]``."""
    if dead_time_s <= 0.0 or not events:
        return horizon, horizon
    act_b = 0.0
    act_s = 0.0
    t_prev = 0.0
    ready_b = 0.0
    ready_s = 0.0
    for t_k, side in events:
        if t_k > t_prev:
            act_b += max(0.0, t_k - max(t_prev, ready_b))
            act_s += max(0.0, t_k - max(t_prev, ready_s))
            t_prev = t_k
        if side == BUY:
            ready_b = max(ready_b, t_k + dead_time_s)
        else:
            ready_s = max(ready_s, t_k + dead_time_s)
    if horizon > t_prev:
        act_b += max(0.0, horizon - max(t_prev, ready_b))
        act_s += max(0.0, horizon - max(t_prev, ready_s))
    return act_b, act_s


def poisson_log_likelihood(
    n_buy: int,
    n_sell: int,
    horizon: float,
    *,
    active_buy_s: float | None = None,
    active_sell_s: float | None = None,
) -> float:
    """Exact maximized log-likelihood of a bivariate homogeneous Poisson process."""
    t_b = horizon if active_buy_s is None else active_buy_s
    t_s = horizon if active_sell_s is None else active_sell_s
    if t_b <= 0.0 or t_s <= 0.0:
        raise ValueError("Effective observation horizon must be positive.")
    ll = 0.0
    if n_buy > 0:
        ll += n_buy * math.log(n_buy / t_b) - n_buy
    if n_sell > 0:
        ll += n_sell * math.log(n_sell / t_s) - n_sell
    return ll


def _project_grad(z: np.ndarray, g: np.ndarray, z_lo: np.ndarray, z_hi: np.ndarray) -> np.ndarray:
    """Zero gradient coordinates that point strictly outside active box constraints."""
    gp = g.copy()
    for j in range(z.size):
        if (z[j] <= z_lo[j] + 1e-12 and gp[j] > 0.0) or (z[j] >= z_hi[j] - 1e-12 and gp[j] < 0.0):
            gp[j] = 0.0
    return gp


def _bfgs_minimize(
    obj_and_grad: Any,
    z0: np.ndarray,
    *,
    z_lo: np.ndarray = _Z_LO,
    z_hi: np.ndarray = _Z_HI,
    max_iter: int = 200,
    gtol: float = 1e-6,
) -> tuple[np.ndarray, float, np.ndarray, bool, int]:
    """Box-aware damped BFGS optimizer with Armijo backtracking line search in pure NumPy."""
    dim = z0.size
    z = np.clip(z0.astype(np.float64), z_lo, z_hi)
    f, g = obj_and_grad(z)
    h_inv = np.eye(dim, dtype=np.float64)
    converged = False
    n_iter = 0
    stall_resets = 0
    for step_idx in range(1, max_iter + 1):
        n_iter = step_idx
        gp = _project_grad(z, g, z_lo, z_hi)
        gnorm = float(np.linalg.norm(gp, ord=np.inf))
        if gnorm < gtol:
            converged = True
            g = gp
            break

        p = -h_inv @ gp
        # Zero descent components blocked by active box constraints
        for j in range(dim):
            if (z[j] <= z_lo[j] + 1e-12 and p[j] < 0.0) or (z[j] >= z_hi[j] - 1e-12 and p[j] > 0.0):
                p[j] = 0.0
        directional = float(np.dot(gp, p))
        if not math.isfinite(directional) or directional >= 0.0:
            h_inv = np.eye(dim, dtype=np.float64)
            p = -gp
            directional = float(np.dot(gp, p))
            if directional >= 0.0:
                converged = gnorm < gtol
                g = gp
                break

        p_norm = float(np.linalg.norm(p))
        if p_norm > 4.0:
            p = p * (4.0 / p_norm)
            directional = float(np.dot(gp, p))

        # Armijo backtracking line search with box projection
        step = 1.0
        c1 = 1e-4
        accepted = False
        z_next = z
        f_next = f
        g_next = g
        for _ in range(35):
            cand = np.clip(z + step * p, z_lo, z_hi)
            f_c, g_c = obj_and_grad(cand)
            actual_dir = float(np.dot(gp, cand - z))
            if math.isfinite(f_c) and f_c <= f + c1 * actual_dir:
                z_next, f_next, g_next = cand, f_c, g_c
                accepted = True
                break
            step *= 0.5

        if not accepted:
            # Retry from steepest projected descent if stale curvature caused line-search failure
            p_sd = -gp
            p_sd_norm = float(np.linalg.norm(p_sd))
            if p_sd_norm > 4.0:
                p_sd = p_sd * (4.0 / p_sd_norm)
            step = 1.0
            for _ in range(35):
                cand = np.clip(z + step * p_sd, z_lo, z_hi)
                f_c, g_c = obj_and_grad(cand)
                actual_dir = float(np.dot(gp, cand - z))
                if math.isfinite(f_c) and f_c <= f + c1 * actual_dir:
                    z_next, f_next, g_next = cand, f_c, g_c
                    accepted = True
                    h_inv = np.eye(dim, dtype=np.float64)
                    break
                step *= 0.5
            if not accepted:
                converged = gnorm < gtol
                g = gp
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

        if f_drop < 1e-14 * (1.0 + abs(f)) and float(np.linalg.norm(s_vec)) < 1e-10:
            gp_next = _project_grad(z, g, z_lo, z_hi)
            gnorm_next = float(np.linalg.norm(gp_next, ord=np.inf))
            if gnorm_next < gtol:
                converged = True
                g = gp_next
                break
            if stall_resets < 2:
                h_inv = np.eye(dim, dtype=np.float64)
                stall_resets += 1
            else:
                converged = False
                g = gp_next
                break

    gp_final = _project_grad(z, g, z_lo, z_hi)
    if float(np.linalg.norm(gp_final, ord=np.inf)) < gtol:
        converged = True
    return z, f, gp_final, converged, n_iter


def fit_bivariate_hawkes_mle(
    events: list[tuple[float, int]],
    horizon: float,
    *,
    dead_time_s: float = 0.0,
    beta_grid: tuple[float, ...] = (0.5, 2.0, 8.0, 30.0),
    rho_grid: tuple[float, ...] = (0.05, 0.35, 0.72),
    max_iter: int = 200,
) -> HawkesFitResult:
    """Fit bivariate exponential Hawkes MLE via multi-start analytical-gradient BFGS."""
    if not math.isfinite(horizon) or horizon <= 0.0:
        raise ValueError("horizon must be finite and positive.")
    if not math.isfinite(dead_time_s) or dead_time_s < 0.0:
        raise ValueError(f"dead_time_s must be finite and >= 0, got {dead_time_s}")
    if len(events) < 5:
        raise ValueError(f"Need at least 5 events to fit Hawkes MLE, got {len(events)}.")

    ordered = sorted(events, key=lambda x: x[0])
    times = np.fromiter((t for t, _ in ordered), dtype=np.float64, count=len(ordered))
    sides = np.fromiter((s for _, s in ordered), dtype=np.int8, count=len(ordered))
    if float(times[0]) < -1e-12 or float(times[-1]) > horizon + 1e-9:
        raise ValueError(
            f"Event timestamps [{times[0]:.4f}, {times[-1]:.4f}] outside [0, {horizon:.4f}]."
        )
    times = np.clip(times, 0.0, horizon)
    ordered_clipped = list(zip(times.tolist(), sides.tolist(), strict=True))

    if dead_time_s > 0.0:
        last_b = -math.inf
        last_s = -math.inf
        for t_ev, s_ev in ordered_clipped:
            if s_ev == BUY:
                if t_ev - last_b < dead_time_s - 1e-12:
                    raise ValueError(
                        f"Events violate per-side refractory dead_time_s={dead_time_s} on BUY "
                        f"(dt={t_ev - last_b:.6g}); apply coalesce_same_side_events first."
                    )
                last_b = t_ev
            else:
                if t_ev - last_s < dead_time_s - 1e-12:
                    raise ValueError(
                        f"Events violate per-side refractory dead_time_s={dead_time_s} on SELL "
                        f"(dt={t_ev - last_s:.6g}); apply coalesce_same_side_events first."
                    )
                last_s = t_ev

    n_events = int(times.size)
    n_buy = int(np.sum(sides == BUY))
    n_sell = n_events - n_buy
    act_b, act_s = active_observation_durations(ordered_clipped, horizon, dead_time_s=dead_time_s)
    if act_b <= 0.0 or act_s <= 0.0:
        raise ValueError(
            f"Active non-refractory observation duration must be positive (got buy={act_b}, sell={act_s})."
        )
    rate_b = max(n_buy / act_b, 1e-4)
    rate_s = max(n_sell / act_s, 1e-4)
    ll_pois = poisson_log_likelihood(n_buy, n_sell, horizon, active_buy_s=act_b, active_sell_s=act_s)

    # Expand parameter box bounds dynamically if empirical rates or timescales exceed defaults
    z_lo = _Z_LO.copy()
    z_hi = _Z_HI.copy()
    z_lo[0] = min(z_lo[0], math.log(rate_b) - 8.0)
    z_lo[1] = min(z_lo[1], math.log(rate_s) - 8.0)
    z_hi[0] = max(z_hi[0], math.log(rate_b) + 4.0)
    z_hi[1] = max(z_hi[1], math.log(rate_s) + 4.0)
    scale_rate = max(rate_b, rate_s, n_events / horizon)
    z_lo[2] = min(z_lo[2], math.log(max(1e-6, 1.0 / horizon)) - 4.0)
    z_hi[2] = max(z_hi[2], math.log(max(1.0, scale_rate)) + 8.0)

    inv_n = 1.0 / float(n_events)

    def _neg_mean_ll_and_grad_z(z: np.ndarray) -> tuple[float, np.ndarray]:
        mu_b, mu_s, alpha_s, alpha_c, beta, rho, phi = _unpack_unconstrained(
            z, z_lo=z_lo, z_hi=z_hi
        )
        ll, g_theta = hawkes_log_likelihood_and_grad(
            times, sides, horizon, mu_b, mu_s, alpha_s, alpha_c, beta, dead_time_s=dead_time_s
        )
        if not math.isfinite(ll):
            return 1e300, np.zeros(5, dtype=np.float64)

        g_mub, g_mus, g_as, g_ac, g_beta = g_theta
        du_b = g_mub * mu_b
        du_s = g_mus * mu_s
        du_beta = (g_beta + g_as * phi * rho + g_ac * (1.0 - phi) * rho) * beta
        du_rho = (g_as * phi + g_ac * (1.0 - phi)) * beta * rho * (1.0 - rho / _RHO_MAX)
        du_phi = (g_as - g_ac) * rho * beta * phi * (1.0 - phi)

        grad_z = -inv_n * np.array([du_b, du_s, du_beta, du_rho, du_phi], dtype=np.float64)
        # Zero derivative on coordinates strictly outside the smooth clipping box
        outside = (z < z_lo) | (z > z_hi)
        if np.any(outside):
            grad_z = np.where(outside, 0.0, grad_z)
        return -ll * inv_n, grad_z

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
                _neg_mean_ll_and_grad_z, z0, z_lo=z_lo, z_hi=z_hi, max_iter=max_iter, gtol=1e-7
            )
            ll_hat = -f_hat * n_events
            if ll_hat > best_ll:
                best_ll = ll_hat
                best_z = z_hat
                best_grad = g_hat
                best_conv = conv
                best_iter = n_it

    mu_b, mu_s, alpha_s, alpha_c, beta, _rho, _phi = _unpack_unconstrained(
        best_z, z_lo=z_lo, z_hi=z_hi
    )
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
    *,
    dead_time_s: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact total, buy-side, and sell-side time-rescaled compensator increments.

    Under the true model starting from zero history (and Type-I per-side refractory dead time
    ``dead_time_s`` when > 0), all three arrays are exact i.i.d. Exp(1).
    """
    if not events:
        empty = np.empty(0, dtype=np.float64)
        return empty, empty, empty

    mu_b = params.mu_buy
    mu_s = params.mu_sell
    a_s = params.alpha_self
    a_c = params.alpha_cross
    beta = params.beta
    use_dt = dead_time_s > 0.0

    def _int_side(
        t_a: float, t_b: float, t_ref: float, r_b_ref: float, r_s_ref: float, is_buy: bool
    ) -> float:
        if t_b <= t_a:
            return 0.0
        dt0 = t_a - t_ref
        dt = t_b - t_a
        if dt0 > 0.0:
            x0 = beta * dt0
            dec0 = math.exp(-x0) if x0 < 700.0 else 0.0
            rb0 = r_b_ref * dec0
            rs0 = r_s_ref * dec0
        else:
            rb0, rs0 = r_b_ref, r_s_ref
        x = beta * dt
        fac = -math.expm1(-x) / beta if x < 700.0 else 1.0 / beta
        if is_buy:
            return mu_b * dt + (a_s * rb0 + a_c * rs0) * fac
        return mu_s * dt + (a_c * rb0 + a_s * rs0) * fac

    inc_tot = np.empty(len(events), dtype=np.float64)
    inc_buy: list[float] = []
    inc_sell: list[float] = []

    acc_b = 0.0
    acc_s = 0.0
    r_b = 0.0
    r_s = 0.0
    pend_b = 0.0
    pend_s = 0.0
    t_prev = 0.0
    ready_b = 0.0
    ready_s = 0.0

    for idx, (t_k, side) in enumerate(events):
        dt = t_k - t_prev
        if dt > 0.0:
            r_b += pend_b
            r_s += pend_s
            pend_b = 0.0
            pend_s = 0.0
            if use_dt:
                db = _int_side(max(t_prev, ready_b), t_k, t_prev, r_b, r_s, True)
                ds = _int_side(max(t_prev, ready_s), t_k, t_prev, r_b, r_s, False)
            else:
                x = beta * dt
                factor = -math.expm1(-x) / beta if x < 700.0 else 1.0 / beta
                db = mu_b * dt + (a_s * r_b + a_c * r_s) * factor
                ds = mu_s * dt + (a_c * r_b + a_s * r_s) * factor
            decay = math.exp(-beta * dt) if beta * dt < 700.0 else 0.0
            r_b *= decay
            r_s *= decay
            t_prev = t_k
        else:
            db = 0.0
            ds = 0.0

        inc_tot[idx] = db + ds
        acc_b += db
        acc_s += ds

        if side == BUY:
            inc_buy.append(acc_b)
            acc_b = 0.0
            pend_b += 1.0
            if use_dt:
                ready_b = max(ready_b, t_k + dead_time_s)
        else:
            inc_sell.append(acc_s)
            acc_s = 0.0
            pend_s += 1.0
            if use_dt:
                ready_s = max(ready_s, t_k + dead_time_s)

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
    if not math.isfinite(horizon) or horizon <= 0.0:
        raise ValueError(f"horizon must be finite and positive, got {horizon}")
    if not math.isfinite(bin_width_s) or bin_width_s <= 0.0:
        raise ValueError(f"bin_width_s must be finite and positive, got {bin_width_s}")
    n_bins = int(math.floor(horizon / bin_width_s))
    if n_bins < 2:
        return 1.0
    bins = np.arange(n_bins + 1, dtype=np.float64) * bin_width_s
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
    dead_time_s: float = 0.0,
    acf_lags: tuple[int, ...] = (1, 2, 3, 5, 10),
    fano_bins_s: tuple[float, ...] = (1.0, 5.0, 10.0, 30.0),
    mc_replications: int = 40,
    seed: int = 20261218,
) -> dict[str, Any]:
    """Compare empirical tape against fitted bivariate Hawkes and rate-matched Poisson null."""
    # 1. Exact time-rescaling theorem KS tests (fitted Hawkes vs dead-time-matched Poisson null)
    tot_h, buy_h, sell_h = bivariate_compensator_increments(
        events, fit.params, dead_time_s=dead_time_s
    )

    act_b, act_s = active_observation_durations(events, horizon, dead_time_s=dead_time_s)
    pois_params = HawkesParams(
        mu_buy=max(fit.n_buy / act_b, 1e-6),
        mu_sell=max(fit.n_sell / act_s, 1e-6),
        alpha_self=0.0,
        alpha_cross=0.0,
        beta=1.0,
    )
    tot_p, buy_p, sell_p = bivariate_compensator_increments(
        events, pois_params, dead_time_s=dead_time_s
    )

    # When the tape is anchored at the first trade (t == 0.0), leading t==0 increments are
    # deterministic Palm-conditioning zeros rather than Exp(1) waiting times; drop them for KS/QQ.
    n_zero_tot = 0
    n_zero_buy = 0
    n_zero_sell = 0
    for t_ev, s_ev in events:
        if t_ev == 0.0:
            n_zero_tot += 1
            if s_ev == BUY:
                n_zero_buy += 1
            else:
                n_zero_sell += 1
        else:
            break
    if n_zero_tot > 0:
        tot_h = tot_h[n_zero_tot:]
        tot_p = tot_p[n_zero_tot:]
        if n_zero_buy > 0:
            buy_h = buy_h[n_zero_buy:]
            buy_p = buy_p[n_zero_buy:]
        if n_zero_sell > 0:
            sell_h = sell_h[n_zero_sell:]
            sell_p = sell_p[n_zero_sell:]

    ks_h_tot = ks_test_exp1(tot_h)
    ks_h_buy = ks_test_exp1(buy_h)
    ks_h_sell = ks_test_exp1(sell_h)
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

    # 3. Monte Carlo envelopes for Fitted Hawkes and Matched-Rate Poisson using exact Type-I
    #    per-side dead-time simulation when dead_time_s > 0 (matching the MLE likelihood).
    rng_h = random.Random(seed)
    rng_p = random.Random(seed + 10_000)
    proc_h = BivariateHawkesProcess(fit.params)
    proc_p = BivariateHawkesProcess(pois_params)

    h_acf_samples: dict[int, list[float]] = {lag: [] for lag in acf_lags}
    p_acf_samples: dict[int, list[float]] = {lag: [] for lag in acf_lags}
    h_fano_samples: dict[float, list[float]] = {bw: [] for bw in fano_bins_s}
    p_fano_samples: dict[float, list[float]] = {bw: [] for bw in fano_bins_s}

    for _ in range(mc_replications):
        sim_h = proc_h.simulate(horizon, rng_h, burn_in=20.0, dead_time_s=dead_time_s)
        sim_p = proc_p.simulate(horizon, rng_p, burn_in=0.0, dead_time_s=dead_time_s)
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

    def _safe_mean(arr: np.ndarray) -> float:
        return float(np.mean(arr)) if arr.size > 0 else 0.0

    def _safe_std(arr: np.ndarray) -> float:
        return float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0

    return {
        "time_rescaling": {
            "hawkes": {
                "total": {
                    "ks_stat": ks_h_tot[0],
                    "p_value": ks_h_tot[1],
                    "mean": _safe_mean(tot_h),
                    "std": _safe_std(tot_h),
                },
                "buy": {"ks_stat": ks_h_buy[0], "p_value": ks_h_buy[1], "mean": _safe_mean(buy_h)},
                "sell": {"ks_stat": ks_h_sell[0], "p_value": ks_h_sell[1], "mean": _safe_mean(sell_h)},
            },
            "poisson": {
                "total": {
                    "ks_stat": ks_p_tot[0],
                    "p_value": ks_p_tot[1],
                    "mean": _safe_mean(tot_p),
                    "std": _safe_std(tot_p),
                },
                "buy": {"ks_stat": ks_p_buy[0], "p_value": ks_p_buy[1], "mean": _safe_mean(buy_p)},
                "sell": {"ks_stat": ks_p_sell[0], "p_value": ks_p_sell[1], "mean": _safe_mean(sell_p)},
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
    """Coalesce same-side aggressive events within per-side Type-I refractory ``window_s``.

    Tracks the last kept buy and sell timestamp independently so intervening opposite-side
    prints do not defeat same-side wave coalescence. Paired with ``dead_time_s=window_s``
    in ``fit_bivariate_hawkes_mle`` and ``bivariate_compensator_increments``, the resulting
    likelihood and time-rescaled Exp(1) compensator are exact and free of dead-time bias.
    """
    if window_s <= 0.0 or not events:
        return list(events)
    last_buy = -math.inf
    last_sell = -math.inf
    out: list[tuple[float, int]] = []
    for t_ev, side in events:
        if side == BUY:
            if (t_ev - last_buy) < window_s:
                continue
            last_buy = t_ev
        else:
            if (t_ev - last_sell) < window_s:
                continue
            last_sell = t_ev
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

    # Group fills sharing exact (ts_ns, side), even if opposite-side fills interleave at the same ts_ns
    grouped_map: dict[tuple[int, int], list[float | int]] = {}
    for tr in ordered:
        ts_ns = int(tr.get("starbase_timestamp") or int(tr["timestamp"]) * 1_000_000)
        side = BUY if tr["direction"] == "buy" else SELL
        amt = float(tr["amount"])
        price = float(tr["price"])
        key = (ts_ns, side)
        if key in grouped_map:
            entry = grouped_map[key]
            entry[0] = float(entry[0]) + amt
            entry[1] = float(entry[1]) + price * amt
            entry[2] = int(entry[2]) + 1
        else:
            grouped_map[key] = [amt, price * amt, 1]

    grouped: list[tuple[int, int, float, float, int]] = [
        (ts_ns, side, float(v[0]), float(v[1]), int(v[2]))
        for (ts_ns, side), v in grouped_map.items()
    ]

    t0_ns = grouped[0][0]
    t_end_ns = grouped[-1][0]
    horizon_s = max(1e-3, (t_end_ns - t0_ns) * 1e-9)

    # Preserve exact timestamps (including true simultaneous opposite-side ties, which our
    # strictly predictable t_j < t_k Hawkes likelihood handles exactly and tie-invariantly).
    events: list[tuple[float, int]] = []
    sizes_usd: list[float] = []
    for ts_ns, side, amt, _vwap_num, _cnt in grouped:
        t_rel = (ts_ns - t0_ns) * 1e-9
        events.append((t_rel, side))
        sizes_usd.append(amt)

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
    """Capture a bounded historical Deribit trade tape plus live post-window L2 book snapshots.

    Note: Because historical trades are pulled backwards over ``[now - window_s, now]`` via
    public REST, ``order_book_start`` and ``order_book_end`` bracket the live fetch call
    (i.e. post-window top-N L2 snapshots) rather than the start of the historical trade window.
    """
    book_start = fetch_deribit_order_book(instrument=instrument, depth=book_depth, timeout=timeout)
    end_ms = int(time_mod.time() * 1000)

    cur_window_s = float(window_s)
    raw_trades: list[dict[str, Any]] = []
    truncated = False
    while True:
        start_ms = end_ms - int(cur_window_s * 1000)
        collected: list[dict[str, Any]] = []
        cursor_ms = start_ms
        seen_seqs: set[int] = set()
        truncated = False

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
            has_more = bool(res.get("has_more", False))
            if not has_more:
                break
            next_cursor = int(batch[-1]["timestamp"])
            if next_cursor < cursor_ms:
                truncated = True
                break
            if added == 0:
                # Over 1000 trades fell in one millisecond; advance cursor by +1 ms and flag truncation
                truncated = True
                if next_cursor + 1 > end_ms:
                    break
                cursor_ms = next_cursor + 1
            else:
                cursor_ms = next_cursor
            if len(collected) >= 25_000:
                truncated = True
                break
        else:
            truncated = True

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
    tape_meta["pagination_truncated"] = truncated

    return {
        "instrument": instrument,
        "requested_window_s": window_s,
        "effective_window_s": cur_window_s,
        "pagination_truncated": truncated,
        "tape_summary": tape_meta,
        "order_book_start": book_start,
        "order_book_end": book_end,
        "events": events,
        "sizes_usd": sizes_usd,
        "horizon_s": horizon_s,
    }
