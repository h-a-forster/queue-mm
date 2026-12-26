"""Bivariate Hawkes process via exact Ogata thinning plus O(1) online intensity tracker.

Intensity dynamics for aggressive buy (+1) and aggressive sell (-1) market orders:
    lambda_b(t) = mu_b + alpha_self * R_b(t) + alpha_cross * R_s(t)
    lambda_s(t) = mu_s + alpha_cross * R_b(t) + alpha_self * R_s(t)
where R_j(t) = sum_{t_k^j < t} exp(-beta * (t - t_k^j)).

For symmetric parameters (mu_b = mu_s = mu), the branching ratio is
    rho = (alpha_self + alpha_cross) / beta < 1
and the exact stationary mean intensity per side is
    E[lambda_i] = mu / (1 - rho).
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

import numpy as np

BUY: int = 1
SELL: int = -1


@dataclass(frozen=True, slots=True)
class HawkesParams:
    """Parameters of a symmetric/asymmetric exponential bivariate Hawkes process."""

    mu_buy: float
    mu_sell: float
    alpha_self: float
    alpha_cross: float
    beta: float

    def __post_init__(self) -> None:
        if not (
            math.isfinite(self.mu_buy)
            and math.isfinite(self.mu_sell)
            and math.isfinite(self.alpha_self)
            and math.isfinite(self.alpha_cross)
            and math.isfinite(self.beta)
        ):
            raise ValueError("All HawkesParams fields must be finite numbers.")
        if self.mu_buy <= 0.0 or self.mu_sell <= 0.0:
            raise ValueError("Baseline intensities mu_buy and mu_sell must be positive.")
        if self.alpha_self < 0.0 or self.alpha_cross < 0.0:
            raise ValueError("Excitation parameters alpha_self and alpha_cross must be >= 0.")
        if self.beta <= 0.0:
            raise ValueError("Decay rate beta must be positive.")
        if self.branching_ratio >= 1.0:
            raise ValueError(
                f"Process is non-stationary: branching ratio rho={self.branching_ratio:.4f} >= 1."
            )

    @classmethod
    def from_target_rate(
        cls,
        target_rate_per_side: float,
        rho: float,
        beta: float = 2.0,
        self_share: float = 0.85,
    ) -> HawkesParams:
        """Construct symmetric Hawkes parameters with fixed stationary mean rate per side.

        Holding ``target_rate_per_side`` constant while sweeping ``rho`` isolates order-flow
        clustering from average trading volume: ``mu = target_rate_per_side * (1 - rho)``.
        """
        if not (0.0 <= rho < 1.0):
            raise ValueError(f"rho must lie in [0, 1), got {rho}")
        if not (0.0 <= self_share <= 1.0):
            raise ValueError(f"self_share must lie in [0, 1], got {self_share}")
        mu = target_rate_per_side * (1.0 - rho)
        alpha_self = self_share * rho * beta
        alpha_cross = (1.0 - self_share) * rho * beta
        return cls(
            mu_buy=mu,
            mu_sell=mu,
            alpha_self=alpha_self,
            alpha_cross=alpha_cross,
            beta=beta,
        )

    @property
    def branching_ratio(self) -> float:
        """Spectral radius rho = (alpha_self + alpha_cross) / beta of the branching matrix."""
        return (self.alpha_self + self.alpha_cross) / self.beta

    @property
    def stationary_intensity_buy(self) -> float:
        """Exact stationary mean intensity E[lambda_buy] under the 2x2 matrix (I - G)^{-1} mu."""
        g_s = self.alpha_self / self.beta
        g_c = self.alpha_cross / self.beta
        det = (1.0 - g_s) ** 2 - g_c**2
        return ((1.0 - g_s) * self.mu_buy + g_c * self.mu_sell) / det

    @property
    def stationary_intensity_sell(self) -> float:
        """Exact stationary mean intensity E[lambda_sell] under the 2x2 matrix (I - G)^{-1} mu."""
        g_s = self.alpha_self / self.beta
        g_c = self.alpha_cross / self.beta
        det = (1.0 - g_s) ** 2 - g_c**2
        return (g_c * self.mu_buy + (1.0 - g_s) * self.mu_sell) / det

    @property
    def stationary_total_intensity(self) -> float:
        return self.stationary_intensity_buy + self.stationary_intensity_sell


class BivariateHawkesProcess:
    """Exact Ogata thinning simulator for an exponential bivariate Hawkes process."""

    def __init__(self, params: HawkesParams) -> None:
        self.params = params

    def simulate(
        self,
        horizon: float,
        rng: random.Random,
        *,
        burn_in: float = 0.0,
        dead_time_s: float = 0.0,
    ) -> list[tuple[float, int]]:
        """Simulate ``(time, side)`` events over ``[0, horizon]`` via exact Ogata thinning.

        If ``burn_in > 0``, simulates over ``[-burn_in, horizon]`` and returns only events
        with ``t >= 0`` so the process starts in its stationary regime.
        If ``dead_time_s > 0``, simulates the exact Type-I per-side refractory dead-time
        Hawkes process where each side's effective intensity is identically zero on
        ``[t_k^i, t_k^i + dead_time_s)`` (no hidden refractory arrivals or excitation).
        """
        if not math.isfinite(horizon) or horizon < 0.0:
            raise ValueError(f"horizon must be finite and >= 0, got {horizon}")
        if not math.isfinite(burn_in) or burn_in < 0.0:
            raise ValueError(f"burn_in must be finite and >= 0, got {burn_in}")
        if not math.isfinite(dead_time_s) or dead_time_s < 0.0:
            raise ValueError(f"dead_time_s must be finite and >= 0, got {dead_time_s}")
        if horizon == 0.0:
            return []

        p = self.params
        mu_b = p.mu_buy
        mu_s = p.mu_sell
        a_s = p.alpha_self
        a_c = p.alpha_cross
        beta = p.beta

        t = -float(burn_in)
        r_b = 0.0
        r_s = 0.0
        ready_b = -math.inf
        ready_s = -math.inf
        use_dt = dead_time_s > 0.0
        events: list[tuple[float, int]] = []

        # Because alpha_s, alpha_c >= 0 and beta > 0, the uncensored total intensity
        # lambda_b(t) + lambda_s(t) is non-increasing between events and everywhere bounds
        # the Type-I dead-time intensity (including across refractory->active transitions).
        lam_b = mu_b
        lam_s = mu_s
        m_bound = lam_b + lam_s

        while True:
            u_dt = rng.random()
            if u_dt <= 1e-15:
                u_dt = 1e-15
            dt = -math.log(u_dt) / m_bound
            t += dt
            if t >= horizon:
                break

            decay = math.exp(-beta * dt)
            r_b *= decay
            r_s *= decay

            lam_b = mu_b + a_s * r_b + a_c * r_s
            lam_s = mu_s + a_c * r_b + a_s * r_s
            lam_tot = lam_b + lam_s
            if use_dt:
                eff_b = lam_b if t >= ready_b else 0.0
                eff_s = lam_s if t >= ready_s else 0.0
                eff_tot = eff_b + eff_s
            else:
                eff_b = lam_b
                eff_tot = lam_tot

            u_acc = rng.random() * m_bound
            if u_acc < eff_b:
                r_b += 1.0
                if use_dt:
                    ready_b = t + dead_time_s
                if t >= 0.0:
                    events.append((t, BUY))
                m_bound = lam_tot + a_s + a_c
            elif u_acc < eff_tot:
                r_s += 1.0
                if use_dt:
                    ready_s = t + dead_time_s
                if t >= 0.0:
                    events.append((t, SELL))
                m_bound = lam_tot + a_s + a_c
            else:
                # Thinned candidate; tighten upper bound to current exact uncensored total intensity
                m_bound = lam_tot

        return events


def compensator_increments(
    events: list[tuple[float, int]],
    params: HawkesParams,
) -> np.ndarray:
    """Exact time-rescaled compensator increments Delta Lambda_k = int_{t_{k-1}}^{t_k} lambda_tot(u) du.

    By the time-rescaling theorem, for an exact realization starting from R_b(0)=R_s(0)=0
    (i.e. ``burn_in=0``), these increments are exact i.i.d. Exp(1).
    """
    if not events:
        return np.empty(0, dtype=np.float64)

    mu_tot = params.mu_buy + params.mu_sell
    alpha_sum = params.alpha_self + params.alpha_cross
    beta = params.beta

    increments = np.empty(len(events), dtype=np.float64)
    t_prev = 0.0
    r_tot = 0.0  # r_b + r_s

    for idx, (t_k, _side) in enumerate(events):
        dt = t_k - t_prev
        if dt < -1e-12:
            raise ValueError(
                f"compensator_increments requires non-decreasing timestamps: got {t_k} < {t_prev}"
            )
        dt = max(0.0, dt)
        x = beta * dt
        decay = math.exp(-x) if x < 700.0 else 0.0
        one_minus_decay = -math.expm1(-x) if x < 700.0 else 1.0
        increments[idx] = mu_tot * dt + (alpha_sum / beta) * r_tot * one_minus_decay
        r_tot = r_tot * decay + 1.0
        t_prev = t_k

    return increments


def empirical_sign_autocorrelation(events: list[tuple[float, int]], lag: int = 1) -> float:
    """Empirical lag-``k`` autocorrelation of aggressive trade signs ``epsilon_n in {-1, +1}``."""
    if lag < 1:
        raise ValueError(f"lag must be >= 1, got {lag}")
    if len(events) <= lag + 2:
        return 0.0
    signs = np.fromiter((s for _, s in events), dtype=np.float64, count=len(events))
    x = signs[:-lag]
    y = signs[lag:]
    xm = x - x.mean()
    ym = y - y.mean()
    denom = float(np.sqrt(np.dot(xm, xm) * np.dot(ym, ym)))
    if denom <= 0.0:
        return 0.0
    return float(np.dot(xm, ym) / denom)


class OnlineHawkesTracker:
    """O(1) online Hawkes intensity estimator updated strictly from public trade prints."""

    def __init__(self, params: HawkesParams) -> None:
        self.params = params
        self.last_time = 0.0
        self.r_buy = 0.0
        self.r_sell = 0.0

    def decay_to(self, time: float) -> tuple[float, float]:
        """Decay kernel states to ``time`` without adding an event and return ``(lam_b, lam_s)``."""
        if not math.isfinite(time):
            raise ValueError(f"OnlineHawkesTracker time must be finite, got {time}")
        dt = time - self.last_time
        if dt < -1e-12:
            raise ValueError(
                f"OnlineHawkesTracker timestamps must be non-decreasing: "
                f"got time={time} < last_time={self.last_time}"
            )
        if dt > 0.0:
            decay = math.exp(-self.params.beta * dt)
            self.r_buy *= decay
            self.r_sell *= decay
            self.last_time = time
        p = self.params
        lam_b = p.mu_buy + p.alpha_self * self.r_buy + p.alpha_cross * self.r_sell
        lam_s = p.mu_sell + p.alpha_cross * self.r_buy + p.alpha_self * self.r_sell
        return lam_b, lam_s

    def observe_trade(self, time: float, aggressor_side: int, weight: float = 1.0) -> tuple[float, float]:
        """Incorporate a public aggressive trade at ``time`` and return updated ``(lam_b, lam_s)``."""
        if aggressor_side not in (BUY, SELL):
            raise ValueError(f"aggressor_side must be BUY ({BUY}) or SELL ({SELL}), got {aggressor_side}")
        if not math.isfinite(weight) or weight < 0.0:
            raise ValueError(f"weight must be finite and >= 0, got {weight}")
        self.decay_to(time)
        if aggressor_side == BUY:
            self.r_buy += weight
        else:
            self.r_sell += weight
        p = self.params
        lam_b = p.mu_buy + p.alpha_self * self.r_buy + p.alpha_cross * self.r_sell
        lam_s = p.mu_sell + p.alpha_cross * self.r_buy + p.alpha_self * self.r_sell
        return lam_b, lam_s
