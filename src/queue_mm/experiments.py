"""Pre-registered reproducible Monte Carlo experiments for queue-mm.

Uses ``numpy.random.SeedSequence`` for deterministic per-path seeding and common random
numbers across compared policies/configurations, asserting < 1e-12 P&L conservation on
100% of simulated paths.
"""

from __future__ import annotations

import json
import math
import os
import random
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from queue_mm.accounting import DEFAULT_MARKOUT_HORIZONS, PathAttribution
from queue_mm.hawkes import (
    BivariateHawkesProcess,
    HawkesParams,
    empirical_sign_autocorrelation,
)
from queue_mm.policies import make_policy
from queue_mm.simulator import SimConfig, run_simulation

POLICY_ORDER: tuple[str, ...] = (
    "naive-fixed",
    "as-textbook",
    "obi-skew",
    "hawkes-toxic",
    "queue-aware-full",
)
HYSTERESIS_GRID: tuple[float, ...] = (0.0, 0.15, 0.25, 0.5, 1.0, 2.0)
LATENCY_GRID_MS: tuple[int, ...] = (0, 5, 20, 50, 100, 250)
HAWKES_RHO_GRID: tuple[float, ...] = (0.0, 0.3, 0.6, 0.8)


def derive_path_seeds(master_seed: int, n_paths: int) -> list[int]:
    """Deterministically derive ``n_paths`` independent 32-bit integer path seeds."""
    ss = np.random.SeedSequence(master_seed)
    return [int(child.generate_state(1, dtype=np.uint32)[0]) for child in ss.spawn(n_paths)]


def _run_worker_batch(
    args: tuple[str, dict[str, Any], SimConfig, list[int]],
) -> list[PathAttribution]:
    policy_name, policy_kwargs, cfg, seeds = args
    policy = make_policy(policy_name, **policy_kwargs)
    return [run_simulation(policy, cfg, seed=s) for s in seeds]


def run_monte_carlo(
    policy_name: str,
    cfg: SimConfig,
    seeds: list[int],
    *,
    policy_kwargs: dict[str, Any] | None = None,
    pool: ProcessPoolExecutor | None = None,
    max_workers: int | None = None,
) -> list[PathAttribution]:
    """Run ``len(seeds)`` independent paths, optionally in parallel, preserving seed order."""
    kwargs = dict(policy_kwargs) if policy_kwargs else {}
    if pool is None or len(seeds) < 8:
        policy = make_policy(policy_name, **kwargs)
        return [run_simulation(policy, cfg, seed=s) for s in seeds]

    n_workers = max_workers or (os.cpu_count() or 4)
    n_chunks = min(n_workers, len(seeds))
    chunk_size = math.ceil(len(seeds) / n_chunks)
    chunks = [seeds[i : i + chunk_size] for i in range(0, len(seeds), chunk_size)]
    tasks = [(policy_name, kwargs, cfg, ch) for ch in chunks]
    results: list[PathAttribution] = []
    for batch in pool.map(_run_worker_batch, tasks):
        results.extend(batch)
    return results


def summarize_paths(attrs: list[PathAttribution]) -> dict[str, Any]:
    """Aggregate path-level exact P&L, markout curves, inventory risk, and 95% CIs."""
    n = len(attrs)
    if n == 0:
        raise ValueError("Cannot summarize an empty list of paths.")

    def _mean_ci95(arr: np.ndarray) -> tuple[float, float]:
        mean = float(np.mean(arr))
        if n <= 1:
            return mean, 0.0
        se = float(np.std(arr, ddof=1) / math.sqrt(n))
        return mean, 1.96 * se

    pnls = np.array([a.exact_total_pnl for a in attrs], dtype=np.float64)
    spreads = np.array([a.gross_spread for a in attrs], dtype=np.float64)
    adv1 = np.array([a.adverse_selection_1s for a in attrs], dtype=np.float64)
    adv5 = np.array([a.adverse_selection_5s for a in attrs], dtype=np.float64)
    adv30 = np.array([a.adverse_selection_30s for a in attrs], dtype=np.float64)
    drift5 = np.array([a.inventory_drift_mtm_5s for a in attrs], dtype=np.float64)
    fees = np.array([a.net_fees for a in attrs], dtype=np.float64)
    inv_sd = np.array([a.inventory_std for a in attrs], dtype=np.float64)
    max_inv = np.array([a.max_abs_inventory for a in attrs], dtype=np.float64)
    vols = np.array([a.total_volume for a in attrs], dtype=np.float64)
    benign = np.array([a.benign_volume for a in attrs], dtype=np.float64)
    toxic = np.array([a.toxic_volume for a in attrs], dtype=np.float64)
    tox_share = np.array(
        [a.toxic_volume / a.total_volume if a.total_volume > 0 else 0.0 for a in attrs],
        dtype=np.float64,
    )
    cr = np.array([a.cancel_replace_count for a in attrs], dtype=np.float64)
    pure_cancels = np.array([a.cancel_count for a in attrs], dtype=np.float64)
    total_cancels = np.array([a.total_cancel_count for a in attrs], dtype=np.float64)
    active_attrs = [a for a in attrs if a.total_volume > 0]
    spr_per_lot = np.array([a.gross_spread_per_lot_ticks for a in active_attrs], dtype=np.float64)
    max_cons_err = float(max(a.max_conservation_error for a in attrs))
    assert max_cons_err < 1e-12, f"Conservation error exceeded 1e-12: {max_cons_err:.3e}"

    pnl_mean, pnl_ci95 = _mean_ci95(pnls)
    pnl_std = float(np.std(pnls, ddof=1)) if n > 1 else 0.0
    session_sharpe = pnl_mean / pnl_std if pnl_std > 1e-15 else 0.0
    # 252-session annualized scaling (treating each simulated session as one trading period)
    ann_sharpe = session_sharpe * math.sqrt(252.0)

    # 5% CVaR (mean of worst 5% sessions) and 5% VaR
    k_tail = max(1, int(math.floor(0.05 * n)))
    sorted_pnls = np.sort(pnls)
    cvar_5 = float(np.mean(sorted_pnls[:k_tail]))
    var_5 = float(np.percentile(pnls, 5))

    spr_mean, spr_ci95 = _mean_ci95(spreads)
    adv5_mean, adv5_ci95 = _mean_ci95(adv5)
    drift5_mean, _ = _mean_ci95(drift5)
    fees_mean, _ = _mean_ci95(fees)
    inv_sd_mean, inv_sd_ci95 = _mean_ci95(inv_sd)
    vol_mean, vol_ci95 = _mean_ci95(vols)
    ben_mean, ben_ci95 = _mean_ci95(benign)
    tox_mean, tox_ci95 = _mean_ci95(toxic)
    tox_pct_mean, tox_pct_ci95 = _mean_ci95(tox_share * 100.0)
    cr_mean, _ = _mean_ci95(cr)
    cancel_mean, _ = _mean_ci95(pure_cancels)
    total_cancel_mean, _ = _mean_ci95(total_cancels)
    spr_lot_mean = float(np.mean(spr_per_lot)) if active_attrs else 0.0

    # Markout curve (mean & 95% CI in ticks at each horizon over active-fill paths)
    markout_curve: dict[str, dict[str, float]] = {}
    n_act = len(active_attrs)
    for tau in DEFAULT_MARKOUT_HORIZONS:
        if n_act == 0:
            markout_curve[str(tau)] = {"mean": 0.0, "ci95": 0.0}
        else:
            arr = np.array([a.markout_curve_ticks[tau] for a in active_attrs], dtype=np.float64)
            m = float(np.mean(arr))
            ci = 1.96 * float(np.std(arr, ddof=1) / math.sqrt(n_act)) if n_act > 1 else 0.0
            markout_curve[str(tau)] = {"mean": m, "ci95": ci}

    net_edge_5s_ticks = spr_lot_mean + markout_curve["5.0"]["mean"]

    return {
        "n_paths": n,
        "pnl_mean": pnl_mean,
        "pnl_ci95": pnl_ci95,
        "pnl_std": pnl_std,
        "session_sharpe": session_sharpe,
        "annualized_sharpe": ann_sharpe,
        "pct_losing_sessions": float(np.mean(pnls < 0.0) * 100.0),
        "var_5pct": var_5,
        "cvar_5pct": cvar_5,
        "gross_spread_mean": spr_mean,
        "gross_spread_ci95": spr_ci95,
        "adverse_selection_1s_mean": float(np.mean(adv1)),
        "adverse_selection_5s_mean": adv5_mean,
        "adverse_selection_5s_ci95": adv5_ci95,
        "adverse_selection_30s_mean": float(np.mean(adv30)),
        "inventory_drift_mtm_5s_mean": drift5_mean,
        "net_fees_mean": fees_mean,
        "max_conservation_error": max_cons_err,
        "inventory_std_mean": inv_sd_mean,
        "inventory_std_ci95": inv_sd_ci95,
        "max_abs_inv_mean": float(np.mean(max_inv)),
        "max_abs_inv_p95": float(np.percentile(max_inv, 95)),
        "max_abs_inv_p99": float(np.percentile(max_inv, 99)),
        "total_volume_mean": vol_mean,
        "total_volume_ci95": vol_ci95,
        "benign_volume_mean": ben_mean,
        "benign_volume_ci95": ben_ci95,
        "toxic_volume_mean": tox_mean,
        "toxic_volume_ci95": tox_ci95,
        "toxic_fill_pct_mean": tox_pct_mean,
        "toxic_fill_pct_ci95": tox_pct_ci95,
        "cancel_replace_mean": cr_mean,
        "cancel_count_mean": cancel_mean,
        "total_cancel_mean": total_cancel_mean,
        "gross_spread_per_lot_ticks": spr_lot_mean,
        "net_edge_5s_ticks": net_edge_5s_ticks,
        "markout_curve_ticks": markout_curve,
    }


def _hawkes_regime_diagnostics(cfg: SimConfig, seed: int) -> dict[str, float]:
    """Verify empirical stationary intensity, sign ACF, and Fano factor for a Hawkes regime."""
    params: HawkesParams = cfg.hawkes_params()
    rng = random.Random(seed)
    horizon = 6000.0
    events = BivariateHawkesProcess(params).simulate(horizon, rng, burn_in=50.0)
    emp_rate_per_side = 0.5 * len(events) / horizon
    acf1 = empirical_sign_autocorrelation(events, lag=1)
    acf2 = empirical_sign_autocorrelation(events, lag=2)
    bins = np.arange(0.0, horizon + 1e-9, 5.0)
    counts, _ = np.histogram([t for t, _ in events], bins=bins)
    fano = float(np.var(counts) / np.mean(counts)) if np.mean(counts) > 0 else 1.0
    return {
        "rho": params.branching_ratio,
        "mu_per_side": params.mu_buy,
        "analytical_rate_per_side": params.stationary_intensity_buy,
        "empirical_rate_per_side": emp_rate_per_side,
        "sign_acf_lag1": acf1,
        "sign_acf_lag2": acf2,
        "fano_factor_5s": fano,
    }


def run_all_experiments(
    *,
    n_paths: int = 400,
    master_seed: int = 20261218,
    output_dir: Path | None = None,
    use_multiprocessing: bool = True,
) -> dict[str, Any]:
    """Execute all 4 pre-registered Monte Carlo experiments and optionally persist JSONs."""
    base_cfg = SimConfig()
    exp1_seeds = derive_path_seeds(master_seed + 1, n_paths)
    exp2_seeds = derive_path_seeds(master_seed + 2, n_paths)
    exp3_seeds = derive_path_seeds(master_seed + 3, n_paths)
    exp4_seeds = derive_path_seeds(master_seed + 4, n_paths)

    pool_cm = ProcessPoolExecutor() if use_multiprocessing else None
    try:
        pool = pool_cm.__enter__() if pool_cm is not None else None

        # --------------------------------------------------------------
        # Exp 1: Curing the Naive-LOB Trap (all 5 policies)
        # --------------------------------------------------------------
        exp1_policies: dict[str, Any] = {}
        for pname in POLICY_ORDER:
            attrs = run_monte_carlo(pname, base_cfg, exp1_seeds, pool=pool)
            exp1_policies[pname] = summarize_paths(attrs)

        exp1 = {
            "experiment": "exp1_policy_comparison",
            "n_paths": n_paths,
            "master_seed": master_seed + 1,
            "config": asdict(base_cfg),
            "policies": exp1_policies,
        }

        # --------------------------------------------------------------
        # Exp 2: Cancel-vs-Queue-Priority Tradeoff (hysteresis sweep)
        # --------------------------------------------------------------
        exp2_rows: list[dict[str, Any]] = []
        for h in HYSTERESIS_GRID:
            kwargs = {
                "hysteresis": h,
                "front_queue_bonus": 0.0,
                "allow_emergency_override": False,
            }
            attrs = run_monte_carlo(
                "queue-aware-full", base_cfg, exp2_seeds, policy_kwargs=kwargs, pool=pool
            )
            row = summarize_paths(attrs)
            row["hysteresis_ticks"] = h
            exp2_rows.append(row)

        exp2 = {
            "experiment": "exp2_hysteresis_tradeoff",
            "n_paths": n_paths,
            "master_seed": master_seed + 2,
            "config": asdict(base_cfg),
            "sweep": exp2_rows,
        }

        # --------------------------------------------------------------
        # Exp 3: Latency & Adverse-Selection Markout Curve
        # --------------------------------------------------------------
        exp3_rows: list[dict[str, Any]] = []
        for lat_ms in LATENCY_GRID_MS:
            cfg_lat = SimConfig(latency_ms=float(lat_ms))
            attrs = run_monte_carlo("queue-aware-full", cfg_lat, exp3_seeds, pool=pool)
            row = summarize_paths(attrs)
            row["latency_ms"] = lat_ms
            exp3_rows.append(row)

        exp3 = {
            "experiment": "exp3_latency_markout",
            "n_paths": n_paths,
            "master_seed": master_seed + 3,
            "base_config": asdict(base_cfg),
            "horizons_s": list(DEFAULT_MARKOUT_HORIZONS),
            "sweep": exp3_rows,
        }

        # --------------------------------------------------------------
        # Exp 4: Hawkes Clustering Stress Test (rho sweep at fixed rate)
        # --------------------------------------------------------------
        exp4_policies_compared = ("as-textbook", "obi-skew", "queue-aware-full")
        exp4_regimes: list[dict[str, Any]] = []
        for idx, rho in enumerate(HAWKES_RHO_GRID):
            cfg_rho = SimConfig(hawkes_rho=rho)
            diag = _hawkes_regime_diagnostics(cfg_rho, seed=master_seed + 400 + idx)
            pol_results: dict[str, Any] = {}
            for pname in exp4_policies_compared:
                attrs = run_monte_carlo(pname, cfg_rho, exp4_seeds, pool=pool)
                pol_results[pname] = summarize_paths(attrs)
            exp4_regimes.append(
                {
                    "rho": rho,
                    "hawkes_diagnostics": diag,
                    "policies": pol_results,
                }
            )

        exp4 = {
            "experiment": "exp4_hawkes_clustering",
            "n_paths": n_paths,
            "master_seed": master_seed + 4,
            "base_config": asdict(base_cfg),
            "policies_compared": list(exp4_policies_compared),
            "regimes": exp4_regimes,
        }
    finally:
        if pool_cm is not None:
            pool_cm.__exit__(None, None, None)

    all_results = {
        "exp1": exp1,
        "exp2": exp2,
        "exp3": exp3,
        "exp4": exp4,
    }

    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        for key, payload in all_results.items():
            (output_dir / f"{key}.json").write_text(
                json.dumps(payload, indent=2), encoding="utf-8"
            )

    return all_results
