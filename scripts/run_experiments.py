"""CLI runner for all 6 pre-registered Monte Carlo experiments in queue-mm."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from queue_mm.experiments import (
    run_all_experiments,
    run_exp5_real_btc_hawkes,
    run_exp6_queue_toxicity_paradox,
)


def _print_exp1_to_4(results: dict) -> None:
    print("\n--- Exp 1: Policy Comparison ---")
    for name, s in results["exp1"]["policies"].items():
        print(
            f"  {name:18s} PnL={s['pnl_mean']:+.4f} +/- {s['pnl_ci95']:.4f} "
            f"Sh={s['annualized_sharpe']:+5.2f} Loss={s['pct_losing_sessions']:4.1f}% "
            f"Spr={s['gross_spread_mean']:+.3f} Adv5={s['adverse_selection_5s_mean']:+.3f} "
            f"InvSD={s['inventory_std_mean']:.2f} Tox={s['toxic_fill_pct_mean']:4.1f}% "
            f"CR={s['cancel_replace_mean']:4.0f} TotC={s['total_cancel_mean']:4.0f} "
            f"MaxErr={s['max_conservation_error']:.1e}"
        )

    print("\n--- Exp 2: Hysteresis Tradeoff ---")
    for row in results["exp2"]["sweep"]:
        print(
            f"  h={row['hysteresis_ticks']:4.2f} PnL={row['pnl_mean']:+.4f} +/- {row['pnl_ci95']:.4f} "
            f"Sh={row['annualized_sharpe']:+5.2f} Ben={row['benign_volume_mean']:5.1f} "
            f"Tox={row['toxic_fill_pct_mean']:4.1f}% Adv5={row['adverse_selection_5s_mean']:+.3f} "
            f"CR={row['cancel_replace_mean']:5.0f}"
        )

    print("\n--- Exp 3: Latency & Markout Curve ---")
    for row in results["exp3"]["sweep"]:
        mo1 = row["markout_curve_ticks"]["1.0"]["mean"]
        mo5 = row["markout_curve_ticks"]["5.0"]["mean"]
        mo30 = row["markout_curve_ticks"]["30.0"]["mean"]
        print(
            f"  lat={row['latency_ms']:3d}ms PnL={row['pnl_mean']:+.4f} Sh={row['annualized_sharpe']:+5.2f} "
            f"MO1={mo1:+.3f}t MO5={mo5:+.3f}t MO30={mo30:+.3f}t Tox={row['toxic_fill_pct_mean']:4.1f}%"
        )

    print("\n--- Exp 4: Hawkes Clustering Stress Test ---")
    for reg in results["exp4"]["regimes"]:
        d = reg["hawkes_diagnostics"]
        print(
            f"  rho={reg['rho']:.1f} (emp_rate={d['empirical_rate_per_side']:.2f}/s vs "
            f"anal={d['analytical_rate_per_side']:.2f}/s, acf1={d['sign_acf_lag1']:+.3f}, "
            f"Fano={d['fano_factor_5s']:.2f})"
        )
        for pname, s in reg["policies"].items():
            print(
                f"    {pname:18s} PnL={s['pnl_mean']:+.4f} InvSD={s['inventory_std_mean']:.2f} "
                f"P95|I|={s['max_abs_inv_p95']:4.1f} P99|I|={s['max_abs_inv_p99']:4.1f} "
                f"CVaR5={s['cvar_5pct']:+.3f}"
            )


def _print_exp5(exp5: dict) -> None:
    m = exp5["hawkes_mle"]
    print(
        f"\n--- Exp 5: Real {exp5['instrument']} Calibrated Hawkes "
        f"(rho={m['branching_ratio_rho']:.3f}, beta={m['beta']:.2f}, "
        f"rate={m['stationary_rate_total']:.2f}/s) ---"
    )
    print("  [Calibrated Real BTC-PERP Hawkes]")
    for name, s in exp5["policies_calibrated_hawkes"].items():
        print(
            f"    {name:18s} PnL={s['pnl_mean']:+.4f} +/- {s['pnl_ci95']:.4f} "
            f"Sh={s['annualized_sharpe']:+6.2f} Loss={s['pct_losing_sessions']:4.1f}% "
            f"Net5={s['net_edge_5s_ticks']:+.3f}t CVaR5={s['cvar_5pct']:+.3f} "
            f"P99|I|={s['max_abs_inv_p99']:4.1f} Tox={s['toxic_fill_pct_mean']:4.1f}% "
            f"MaxErr={s['max_conservation_error']:.1e}"
        )
    print("  [Rate-Matched Poisson Counterfactual]")
    for name, s in exp5["policies_rate_matched_poisson"].items():
        print(
            f"    {name:18s} PnL={s['pnl_mean']:+.4f} +/- {s['pnl_ci95']:.4f} "
            f"Sh={s['annualized_sharpe']:+6.2f} Loss={s['pct_losing_sessions']:4.1f}% "
            f"Net5={s['net_edge_5s_ticks']:+.3f}t CVaR5={s['cvar_5pct']:+.3f} "
            f"P99|I|={s['max_abs_inv_p99']:4.1f}"
        )


def _print_exp6(exp6: dict) -> None:
    print("\n--- Exp 6: Queue-Position & Quote-Age Toxicity Paradox ---")
    for pname in exp6["policies_compared"]:
        pdata = exp6["policies"][pname]
        qt = pdata["queue_toxicity"]
        ov = qt["overall"]
        print(
            f"  {pname} (fills={ov['n_fills']}, MO5={ov['markout_5s_ticks']:+.3f}t, "
            f"Net5={ov['net_edge_5s_ticks']:+.3f}t, MaxErr={pdata['path_summary']['max_conservation_error']:.1e})"
        )
        print("    By Initial q_ahead:")
        for b in qt["by_initial_q_ahead"]:
            print(
                f"      {b['label']:16s} n={b['n_fills']:5d} ({b['fill_share_pct']:4.1f}%) "
                f"MO1={b['markout_1s_ticks']:+.3f} MO5={b['markout_5s_ticks']:+.3f} "
                f"MO30={b['markout_30s_ticks']:+.3f} Net5={b['net_edge_5s_ticks']:+.3f} "
                f"Tox={b['toxic_sweep_pct']:4.1f}%"
            )
        print("    By Quote Age:")
        for b in qt["by_quote_age"]:
            print(
                f"      {b['label']:16s} n={b['n_fills']:5d} ({b['fill_share_pct']:4.1f}%) "
                f"MO1={b['markout_1s_ticks']:+.3f} MO5={b['markout_5s_ticks']:+.3f} "
                f"MO30={b['markout_30s_ticks']:+.3f} Net5={b['net_edge_5s_ticks']:+.3f} "
                f"Tox={b['toxic_sweep_pct']:4.1f}%"
            )
        print("    By Queue x Flow Regime:")
        for b in qt["by_queue_x_regime"]:
            print(
                f"      {b['label']:18s} n={b['n_fills']:5d} ({b['fill_share_pct']:4.1f}%) "
                f"MO5={b['markout_5s_ticks']:+.3f} Net5={b['net_edge_5s_ticks']:+.3f} "
                f"Tox={b['toxic_sweep_pct']:4.1f}%"
            )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run queue-mm Monte Carlo experiments.")
    parser.add_argument("--paths", type=int, default=400, help="Paths per experiment config.")
    parser.add_argument("--seed", type=int, default=20261218, help="Master SeedSequence seed.")
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("results"),
        help="Output directory for serialized JSON summaries.",
    )
    parser.add_argument(
        "--calibration",
        type=Path,
        default=Path("data/deribit_btc_perp_calibration.json"),
        help="Calibration JSON for Exp 5.",
    )
    parser.add_argument(
        "--experiments",
        choices=("core", "extended", "all"),
        default="all",
        help="Which suite to run: core (1-4), extended (5-6), or all (1-6).",
    )
    parser.add_argument(
        "--no-mp", action="store_true", help="Disable multiprocessing (single-process mode)."
    )
    args = parser.parse_args()

    t0 = time.perf_counter()
    if args.experiments in ("core", "all"):
        results = run_all_experiments(
            n_paths=args.paths,
            master_seed=args.seed,
            output_dir=args.out,
            use_multiprocessing=not args.no_mp,
        )
        _print_exp1_to_4(results)

    if args.experiments in ("extended", "all"):
        exp5 = run_exp5_real_btc_hawkes(
            calibration_path=args.calibration,
            n_paths=args.paths,
            master_seed=args.seed,
            output_dir=args.out,
            use_multiprocessing=not args.no_mp,
        )
        _print_exp5(exp5)
        exp6 = run_exp6_queue_toxicity_paradox(
            n_paths=args.paths,
            master_seed=args.seed,
            output_dir=args.out,
            use_multiprocessing=not args.no_mp,
        )
        _print_exp6(exp6)

    elapsed = time.perf_counter() - t0
    print(f"\nCompleted {args.experiments} experiments ({args.paths} paths/config) in {elapsed:.1f}s")


if __name__ == "__main__":
    main()
