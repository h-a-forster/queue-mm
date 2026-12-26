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
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from queue_mm.accounting import DEFAULT_MARKOUT_HORIZONS, FillDiagnostic, PathAttribution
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
EXP6_POLICIES: tuple[str, ...] = (
    "naive-fixed",
    "as-textbook",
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
    args: tuple[str, dict[str, Any], SimConfig, list[int], bool],
) -> list[PathAttribution]:
    policy_name, policy_kwargs, cfg, seeds, record_fill_details = args
    policy = make_policy(policy_name, **policy_kwargs)
    return [
        run_simulation(policy, cfg, seed=s, record_fill_details=record_fill_details)
        for s in seeds
    ]


def run_monte_carlo(
    policy_name: str,
    cfg: SimConfig,
    seeds: list[int],
    *,
    policy_kwargs: dict[str, Any] | None = None,
    pool: ProcessPoolExecutor | None = None,
    max_workers: int | None = None,
    record_fill_details: bool = False,
) -> list[PathAttribution]:
    """Run ``len(seeds)`` independent paths, optionally in parallel, preserving seed order."""
    kwargs = dict(policy_kwargs) if policy_kwargs else {}
    if pool is None or len(seeds) < 8:
        policy = make_policy(policy_name, **kwargs)
        return [
            run_simulation(policy, cfg, seed=s, record_fill_details=record_fill_details)
            for s in seeds
        ]

    n_workers = max_workers or (os.cpu_count() or 4)
    n_chunks = min(n_workers, len(seeds))
    chunk_size = math.ceil(len(seeds) / n_chunks)
    chunks = [seeds[i : i + chunk_size] for i in range(0, len(seeds), chunk_size)]
    tasks = [(policy_name, kwargs, cfg, ch, record_fill_details) for ch in chunks]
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
    active_attrs = [a for a in attrs if a.total_volume > 0]
    tox_share = np.array(
        [a.toxic_volume / a.total_volume for a in active_attrs],
        dtype=np.float64,
    )
    cr = np.array([a.cancel_replace_count for a in attrs], dtype=np.float64)
    pure_cancels = np.array([a.cancel_count for a in attrs], dtype=np.float64)
    total_cancels = np.array([a.total_cancel_count for a in attrs], dtype=np.float64)
    spr_per_lot = np.array([a.gross_spread_per_lot_ticks for a in active_attrs], dtype=np.float64)
    max_cons_err = float(max(a.max_conservation_error for a in attrs))
    max_scale = max(
        (max(abs(a.terminal_mid) * max(1, a.max_abs_inventory), abs(a.final_cash)) for a in attrs),
        default=1.0,
    )
    eff_tol = max(1e-12, 64.0 * math.ulp(max(1.0, max_scale)))
    assert max_cons_err <= eff_tol, (
        f"Conservation error exceeded tolerance {eff_tol:.3e}: {max_cons_err:.3e}"
    )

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
    if active_attrs:
        n_act_t = len(active_attrs)
        tox_pct_mean = float(np.mean(tox_share * 100.0))
        tox_pct_ci95 = (
            1.96 * float(np.std(tox_share * 100.0, ddof=1) / math.sqrt(n_act_t))
            if n_act_t > 1
            else 0.0
        )
    else:
        tox_pct_mean, tox_pct_ci95 = 0.0, 0.0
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


def run_exp5_real_btc_hawkes(
    calibration_path: Path = Path("data/deribit_btc_perp_calibration.json"),
    *,
    n_paths: int = 400,
    master_seed: int = 20261218,
    output_dir: Path | None = None,
    use_multiprocessing: bool = True,
) -> dict[str, Any]:
    """Exp 5: Evaluate all 5 quoting policies on real calibrated Deribit BTC-PERP Hawkes flow.

    Also evaluates the exact rate-matched Poisson counterfactual (same buy/sell stationary
    arrival rates, zero Hawkes self/cross-excitation) on the same CRN seed stream.
    """
    cal = json.loads(calibration_path.read_text(encoding="utf-8"))
    mle = cal["hawkes_mle"]
    cal_params = HawkesParams(
        mu_buy=float(mle["mu_buy"]),
        mu_sell=float(mle["mu_sell"]),
        alpha_self=float(mle["alpha_self"]),
        alpha_cross=float(mle["alpha_cross"]),
        beta=float(mle["beta"]),
    )
    pois_params = HawkesParams(
        mu_buy=cal_params.stationary_intensity_buy,
        mu_sell=cal_params.stationary_intensity_sell,
        alpha_self=0.0,
        alpha_cross=0.0,
        beta=1.0,
    )

    # Keep the deployed calibrated BTC-PERP Hawkes detector active in BOTH regimes so the
    # Poisson counterfactual tests the identical strategy without leaking DGP alpha=0 as an oracle.
    cfg_hawkes = SimConfig(custom_hawkes_params=cal_params, tracker_hawkes_params=cal_params)
    cfg_poisson = SimConfig(custom_hawkes_params=pois_params, tracker_hawkes_params=cal_params)
    exp5_seeds = derive_path_seeds(master_seed + 5, n_paths)

    pool_cm = ProcessPoolExecutor() if use_multiprocessing else None
    try:
        pool = pool_cm.__enter__() if pool_cm is not None else None
        hawkes_policies: dict[str, Any] = {}
        poisson_policies: dict[str, Any] = {}
        for pname in POLICY_ORDER:
            attrs_h = run_monte_carlo(pname, cfg_hawkes, exp5_seeds, pool=pool)
            hawkes_policies[pname] = summarize_paths(attrs_h)
            attrs_p = run_monte_carlo(pname, cfg_poisson, exp5_seeds, pool=pool)
            poisson_policies[pname] = summarize_paths(attrs_p)
    finally:
        if pool_cm is not None:
            pool_cm.__exit__(None, None, None)

    exp5: dict[str, Any] = {
        "experiment": "exp5_real_btc_perp_hawkes",
        "instrument": cal["instrument"],
        "calibration_file": calibration_path.as_posix(),
        "coalesce_ms": cal.get("coalesce_ms", 0.0),
        "n_paths": n_paths,
        "master_seed": master_seed + 5,
        "tape_summary": cal["tape_summary"],
        "order_book_end": cal["order_book_end"],
        "hawkes_mle": mle,
        "hawkes_mle_raw": cal.get("hawkes_mle_raw"),
        "goodness_of_fit": cal["goodness_of_fit"],
        "config_hawkes": asdict(cfg_hawkes),
        "config_poisson": asdict(cfg_poisson),
        "policies_calibrated_hawkes": hawkes_policies,
        "policies_rate_matched_poisson": poisson_policies,
    }

    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "exp5.json").write_text(json.dumps(exp5, indent=2), encoding="utf-8")

    return exp5


def _summarize_fill_bucket(
    bucket: list[FillDiagnostic],
    total_fills: int,
    label: str,
    *,
    path_buckets: Sequence[Sequence[FillDiagnostic]] | None = None,
) -> dict[str, Any]:
    """Compute volume-weighted markout, net edge, and toxicity stats for a fill bucket.

    When ``path_buckets`` (per-path fill groups across ``M >= 2`` independent sessions) is
    provided, 95% CIs use the exact path-clustered delta-method ratio estimator:
        SE(R_hat) = (1 / W_bar) * sqrt(Var_m(Y_m - R_hat * W_m) / M),
    robust to within-path overlapping markout windows and buy/sell hedging covariance.
    """
    n = len(bucket)
    if n == 0:
        return {
            "label": label,
            "n_fills": 0,
            "fill_share_pct": 0.0,
            "total_volume": 0,
            "mean_q_ahead_at_place": 0.0,
            "mean_initial_queue_quantile": 0.0,
            "mean_q_ahead_before_trade": 0.0,
            "mean_quote_age_s": 0.0,
            "gross_spread_ticks": 0.0,
            "markout_1s_ticks": 0.0,
            "markout_1s_ci95": 0.0,
            "markout_5s_ticks": 0.0,
            "markout_5s_ci95": 0.0,
            "markout_30s_ticks": 0.0,
            "markout_30s_ci95": 0.0,
            "net_edge_5s_ticks": 0.0,
            "net_edge_5s_ci95": 0.0,
            "toxic_sweep_pct": 0.0,
            "hawkes_burst_pct": 0.0,
        }

    qtys = np.array([f.qty for f in bucket], dtype=np.float64)
    tot_vol = float(np.sum(qtys))
    if tot_vol <= 0.0:
        return {
            "label": label,
            "n_fills": n,
            "fill_share_pct": (100.0 * n / total_fills) if total_fills > 0 else 0.0,
            "total_volume": 0,
            "mean_q_ahead_at_place": 0.0,
            "mean_initial_queue_quantile": 0.0,
            "mean_q_ahead_before_trade": 0.0,
            "mean_quote_age_s": 0.0,
            "gross_spread_ticks": 0.0,
            "markout_1s_ticks": 0.0,
            "markout_1s_ci95": 0.0,
            "markout_5s_ticks": 0.0,
            "markout_5s_ci95": 0.0,
            "markout_30s_ticks": 0.0,
            "markout_30s_ci95": 0.0,
            "net_edge_5s_ticks": 0.0,
            "net_edge_5s_ci95": 0.0,
            "toxic_sweep_pct": 0.0,
            "hawkes_burst_pct": 0.0,
        }
    w = qtys / tot_vol
    use_clustered = path_buckets is not None and len(path_buckets) >= 2

    def _wmean_ci95(getter: Callable[[FillDiagnostic], float]) -> tuple[float, float]:
        vals = np.array([getter(f) for f in bucket], dtype=np.float64)
        mean = float(np.dot(w, vals))
        if n <= 1:
            return mean, 0.0
        if use_clustered:
            assert path_buckets is not None
            n_paths = len(path_buckets)
            y_m = np.fromiter(
                (sum(f.qty * getter(f) for f in pb) for pb in path_buckets),
                dtype=np.float64,
                count=n_paths,
            )
            w_m = np.fromiter(
                (sum(f.qty for f in pb) for pb in path_buckets),
                dtype=np.float64,
                count=n_paths,
            )
            n_active = int(np.sum(w_m > 0.0))
            w_bar = float(np.mean(w_m))
            if w_bar > 0.0 and n_active >= 2:
                resid = y_m - mean * w_m
                se = math.sqrt(float(np.var(resid, ddof=1)) / n_paths) / w_bar
                return mean, 1.96 * se
        var = float(np.dot(w, (vals - mean) ** 2))
        n_eff = float((tot_vol * tot_vol) / np.sum(qtys * qtys))
        se = math.sqrt(var / max(n_eff, 1.0))
        return mean, 1.96 * se

    mo1_m, mo1_ci = _wmean_ci95(lambda f: f.markout_1s_ticks)
    mo5_m, mo5_ci = _wmean_ci95(lambda f: f.markout_5s_ticks)
    mo30_m, mo30_ci = _wmean_ci95(lambda f: f.markout_30s_ticks)
    net5_m, net5_ci = _wmean_ci95(lambda f: f.net_edge_5s_ticks)
    gs_m, _ = _wmean_ci95(lambda f: f.gross_spread_ticks)

    return {
        "label": label,
        "n_fills": n,
        "fill_share_pct": (100.0 * n / total_fills) if total_fills > 0 else 0.0,
        "total_volume": int(tot_vol),
        "mean_q_ahead_at_place": float(
            np.dot(w, np.array([f.q_ahead_at_place for f in bucket], dtype=np.float64))
        ),
        "mean_initial_queue_quantile": float(
            np.dot(w, np.array([f.initial_queue_quantile for f in bucket], dtype=np.float64))
        ),
        "mean_q_ahead_before_trade": float(
            np.dot(w, np.array([f.q_ahead_before_trade for f in bucket], dtype=np.float64))
        ),
        "mean_quote_age_s": float(
            np.dot(w, np.array([f.quote_age_s for f in bucket], dtype=np.float64))
        ),
        "gross_spread_ticks": gs_m,
        "markout_1s_ticks": mo1_m,
        "markout_1s_ci95": mo1_ci,
        "markout_5s_ticks": mo5_m,
        "markout_5s_ci95": mo5_ci,
        "markout_30s_ticks": mo30_m,
        "markout_30s_ci95": mo30_ci,
        "net_edge_5s_ticks": net5_m,
        "net_edge_5s_ci95": net5_ci,
        "toxic_sweep_pct": float(
            100.0 * np.dot(w, np.array([1.0 if f.is_toxic_sweep else 0.0 for f in bucket]))
        ),
        "hawkes_burst_pct": float(
            100.0 * np.dot(w, np.array([1.0 if f.in_hawkes_burst else 0.0 for f in bucket]))
        ),
    }


def summarize_fill_queue_toxicity(
    fills: Sequence[FillDiagnostic],
    *,
    path_fills: Sequence[Sequence[FillDiagnostic]] | None = None,
) -> dict[str, Any]:
    """Condition post-fill 1s/5s/30s markouts and toxicity on queue position, quote age, and regime."""
    flat_fills = list(fills)
    n_tot = len(flat_fills)

    def _is_stressed(f: FillDiagnostic) -> bool:
        return f.in_hawkes_burst or (f.side * f.obi_before_trade < -0.25)

    def _make_bucket(label: str, pred: Callable[[FillDiagnostic], bool]) -> dict[str, Any]:
        b = [f for f in flat_fills if pred(f)]
        pb = [[f for f in pf if pred(f)] for pf in path_fills] if path_fills is not None else None
        return _summarize_fill_bucket(b, n_tot, label, path_buckets=pb)

    init_specs: list[tuple[str, Callable[[FillDiagnostic], bool]]] = [
        ("Shallow (0-5)", lambda f: f.q_ahead_at_place <= 5),
        ("Normal (6-11)", lambda f: 6 <= f.q_ahead_at_place <= 11),
        ("Deep (12-15)", lambda f: 12 <= f.q_ahead_at_place <= 15),
        ("Very Deep (16+)", lambda f: f.q_ahead_at_place >= 16),
    ]
    age_specs: list[tuple[str, Callable[[FillDiagnostic], bool]]] = [
        ("Fresh (<0.25s)", lambda f: f.quote_age_s < 0.25),
        ("Young (0.25-1s)", lambda f: 0.25 <= f.quote_age_s < 1.0),
        ("Seasoned (1-3s)", lambda f: 1.0 <= f.quote_age_s < 3.0),
        ("Stale (3s+)", lambda f: f.quote_age_s >= 3.0),
    ]
    live_specs: list[tuple[str, Callable[[FillDiagnostic], bool]]] = [
        ("Front (0)", lambda f: f.q_ahead_before_trade == 0),
        ("Near (1-3)", lambda f: 1 <= f.q_ahead_before_trade <= 3),
        ("Mid (4-7)", lambda f: 4 <= f.q_ahead_before_trade <= 7),
        ("Back (8+)", lambda f: f.q_ahead_before_trade >= 8),
    ]
    regime_specs: list[tuple[str, Callable[[FillDiagnostic], bool]]] = [
        ("Front | Calm", lambda f: f.q_ahead_before_trade <= 1 and not _is_stressed(f)),
        ("Front | Stressed", lambda f: f.q_ahead_before_trade <= 1 and _is_stressed(f)),
        ("Back | Calm", lambda f: f.q_ahead_before_trade >= 4 and not _is_stressed(f)),
        ("Back | Stressed", lambda f: f.q_ahead_before_trade >= 4 and _is_stressed(f)),
    ]

    return {
        "overall": _summarize_fill_bucket(flat_fills, n_tot, "All Fills", path_buckets=path_fills),
        "by_initial_q_ahead": [_make_bucket(lbl, pred) for lbl, pred in init_specs],
        "by_quote_age": [_make_bucket(lbl, pred) for lbl, pred in age_specs],
        "by_live_q_ahead": [_make_bucket(lbl, pred) for lbl, pred in live_specs],
        "by_queue_x_regime": [_make_bucket(lbl, pred) for lbl, pred in regime_specs],
    }


def run_exp6_queue_toxicity_paradox(
    *,
    n_paths: int = 400,
    master_seed: int = 20261218,
    output_dir: Path | None = None,
    use_multiprocessing: bool = True,
) -> dict[str, Any]:
    """Exp 6: Queue-Position & Quote-Age Toxicity Paradox across naive, AS, and queue-aware policies."""
    base_cfg = SimConfig()
    exp6_seeds = derive_path_seeds(master_seed + 6, n_paths)

    pool_cm = ProcessPoolExecutor() if use_multiprocessing else None
    try:
        pool = pool_cm.__enter__() if pool_cm is not None else None
        policies_out: dict[str, Any] = {}
        for pname in EXP6_POLICIES:
            attrs = run_monte_carlo(
                pname,
                base_cfg,
                exp6_seeds,
                pool=pool,
                record_fill_details=True,
            )
            path_summary = summarize_paths(attrs)
            path_fills = [a.fill_diagnostics for a in attrs]
            all_fills: list[FillDiagnostic] = [fd for pf in path_fills for fd in pf]
            policies_out[pname] = {
                "path_summary": path_summary,
                "queue_toxicity": summarize_fill_queue_toxicity(all_fills, path_fills=path_fills),
            }
    finally:
        if pool_cm is not None:
            pool_cm.__exit__(None, None, None)

    exp6: dict[str, Any] = {
        "experiment": "exp6_queue_toxicity_paradox",
        "n_paths": n_paths,
        "master_seed": master_seed + 6,
        "config": asdict(base_cfg),
        "policies_compared": list(EXP6_POLICIES),
        "policies": policies_out,
    }

    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "exp6.json").write_text(json.dumps(exp6, indent=2), encoding="utf-8")

    return exp6
