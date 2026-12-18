"""CLI runner for all 4 pre-registered Monte Carlo experiments in queue-mm."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from queue_mm.experiments import run_all_experiments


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
        "--no-mp", action="store_true", help="Disable multiprocessing (single-process mode)."
    )
    args = parser.parse_args()

    t0 = time.perf_counter()
    results = run_all_experiments(
        n_paths=args.paths,
        master_seed=args.seed,
        output_dir=args.out,
        use_multiprocessing=not args.no_mp,
    )
    elapsed = time.perf_counter() - t0

    print(f"Completed all 4 experiments ({args.paths} paths/config) in {elapsed:.1f}s")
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


if __name__ == "__main__":
    main()
