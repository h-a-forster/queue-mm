"""Capture a bounded 5-min public Deribit BTC-PERPETUAL tape + L2 book and fit bivariate Hawkes MLE.

Saves a compact JSON artifact (~130 KB) to ``data/deribit_btc_perp_calibration.json`` containing:
- Public L2 top-5 order book snapshots (bracketing the REST capture fetch)
- Nanosecond-aggregated aggressive market-order arrival tape
- Exact O(N) bivariate exponential Hawkes MLE at BOTH:
  1. Raw nanosecond matching-engine timescale (0 ms coalescence)
  2. Reaction-scale order-wave timescale (default 10 ms per-side Type-I refractory coalescence)
- Time-rescaling Exp(1) KS goodness-of-fit, trade-sign ACF, and multi-horizon Fano overdispersion
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

from queue_mm.calibrate import (
    capture_deribit_btc_perp_window,
    coalesce_same_side_events,
    evaluate_goodness_of_fit,
    fit_bivariate_hawkes_mle,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Capture public Deribit BTC-PERPETUAL trade tape + L2 book and fit bivariate Hawkes MLE."
    )
    parser.add_argument("--instrument", type=str, default="BTC-PERPETUAL")
    parser.add_argument("--window-s", type=float, default=300.0, help="Target capture window in seconds.")
    parser.add_argument(
        "--min-orders",
        type=int,
        default=1000,
        help="Minimum aggregated aggressive orders (auto-extends up to 30m if quiet).",
    )
    parser.add_argument(
        "--coalesce-ms",
        type=float,
        default=10.0,
        help="Per-side Type-I refractory coalescence window (ms) for reaction-scale Hawkes fit.",
    )
    parser.add_argument(
        "--from-file",
        type=Path,
        default=None,
        help="Optional existing calibration JSON to re-fit offline without hitting network.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("data/deribit_btc_perp_calibration.json"),
        help="Output JSON path.",
    )
    parser.add_argument("--mc-reps", type=int, default=80, help="MC replications for GOF envelopes.")
    parser.add_argument("--seed", type=int, default=20261218, help="RNG seed for GOF MC envelopes.")
    args = parser.parse_args()

    t0 = time.perf_counter()
    if args.from_file is not None:
        prev = json.loads(args.from_file.read_text(encoding="utf-8"))
        events_raw = [(float(t), int(s)) for t, s in prev["events_compact"]]
        horizon_s = float(prev["tape_summary"]["horizon_s"])
        capture_meta = {
            "instrument": prev["instrument"],
            "requested_window_s": prev["requested_window_s"],
            "effective_window_s": prev["effective_window_s"],
            "tape_summary": prev["tape_summary"],
            "order_book_start": prev["order_book_start"],
            "order_book_end": prev["order_book_end"],
        }
    else:
        capture = capture_deribit_btc_perp_window(
            instrument=args.instrument,
            window_s=args.window_s,
            min_orders=args.min_orders,
        )
        events_raw = capture["events"]
        horizon_s = float(capture["horizon_s"])
        capture_meta = {
            "instrument": capture["instrument"],
            "requested_window_s": capture["requested_window_s"],
            "effective_window_s": capture["effective_window_s"],
            "tape_summary": capture["tape_summary"],
            "order_book_start": capture["order_book_start"],
            "order_book_end": capture["order_book_end"],
        }

    # 1. Raw nanosecond matching-engine timescale fit (dead_time_s = 0)
    fit_raw = fit_bivariate_hawkes_mle(events_raw, horizon_s, dead_time_s=0.0)
    gof_raw = evaluate_goodness_of_fit(
        events_raw,
        horizon_s,
        fit_raw,
        dead_time_s=0.0,
        mc_replications=args.mc_reps,
        seed=args.seed,
    )

    # 2. Reaction-scale order-wave fit with exact Type-I per-side refractory dead-time adjustment
    dead_time_s = max(0.0, args.coalesce_ms * 1e-3)
    events_wave = coalesce_same_side_events(events_raw, dead_time_s)
    fit_wave = fit_bivariate_hawkes_mle(events_wave, horizon_s, dead_time_s=dead_time_s)
    gof_wave = evaluate_goodness_of_fit(
        events_wave,
        horizon_s,
        fit_wave,
        dead_time_s=dead_time_s,
        mc_replications=args.mc_reps,
        seed=args.seed + 1,
    )
    elapsed = time.perf_counter() - t0

    compact_events = [[round(t, 9), int(s)] for t, s in events_raw]
    payload: dict[str, Any] = {
        "source": "Deribit public REST API (get_last_trades_by_instrument_and_time + get_order_book)",
        "instrument": capture_meta["instrument"],
        "requested_window_s": capture_meta["requested_window_s"],
        "effective_window_s": capture_meta["effective_window_s"],
        "coalesce_ms": args.coalesce_ms,
        "tape_summary": capture_meta["tape_summary"],
        "order_book_start": capture_meta["order_book_start"],
        "order_book_end": capture_meta["order_book_end"],
        "hawkes_mle_raw": fit_raw.to_dict(),
        "goodness_of_fit_raw": gof_raw,
        "hawkes_mle": fit_wave.to_dict(),
        "goodness_of_fit": gof_wave,
        "events_compact": compact_events,
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    size_kb = args.out.stat().st_size / 1024.0

    m = fit_wave.to_dict()
    mr = fit_raw.to_dict()
    tr_h = gof_wave["time_rescaling"]["hawkes"]
    tr_p = gof_wave["time_rescaling"]["poisson"]
    ts = capture_meta["tape_summary"]
    bk = capture_meta["order_book_end"]
    print(f"Calibrated {capture_meta['instrument']} in {elapsed:.1f}s -> {args.out} ({size_kb:.1f} KB)")
    print(
        f"  Tape: {ts['raw_trade_prints']} raw prints -> {ts['aggregated_aggressive_orders']} ns orders "
        f"-> {m['n_events']} {args.coalesce_ms:.0f}ms-coalesced waves over {horizon_s:.1f}s"
    )
    print(
        f"  L2 Book: bid={bk['best_bid_price']:.1f} (${bk['best_bid_amount_usd']:,.0f}) / "
        f"ask={bk['best_ask_price']:.1f} (${bk['best_ask_amount_usd']:,.0f}), spread=${bk['spread_usd']:.2f}"
    )
    print(
        f"  Raw (0ms) MLE:  beta={mr['beta']:.1f}, rho={mr['branching_ratio_rho']:.3f}, "
        f"self={mr['self_excitation_share']:.3f}, dLL={mr['delta_log_likelihood']:+.1f}, "
        f"KS {gof_raw['time_rescaling']['poisson']['total']['ks_stat']:.3f} -> "
        f"{gof_raw['time_rescaling']['hawkes']['total']['ks_stat']:.4f}"
    )
    print(
        f"  Wave ({args.coalesce_ms:.0f}ms) MLE: mu=({m['mu_buy']:.3f}, {m['mu_sell']:.3f}), "
        f"alpha=({m['alpha_self']:.3f}, {m['alpha_cross']:.3f}), beta={m['beta']:.3f}, "
        f"rho={m['branching_ratio_rho']:.3f}, self={m['self_excitation_share']:.3f}, "
        f"dLL={m['delta_log_likelihood']:+.1f}, dBIC={m['bic_hawkes']-m['bic_poisson']:+.1f}"
    )
    print(
        f"  Wave Time-Rescaling KS: Poisson D={tr_p['total']['ks_stat']:.4f} (p={tr_p['total']['p_value']:.2e}) "
        f"-> Hawkes D={tr_h['total']['ks_stat']:.4f} (p={tr_h['total']['p_value']:.4f}; "
        f"buy p={tr_h['buy']['p_value']:.4f}, sell p={tr_h['sell']['p_value']:.4f})"
    )
    print(
        f"  Wave Sign ACF(1): Emp={gof_wave['sign_acf']['empirical']['1']:+.3f} | "
        f"Hawkes={gof_wave['sign_acf']['hawkes_mc']['1']['mean']:+.3f} | "
        f"Poisson={gof_wave['sign_acf']['poisson_mc']['1']['mean']:+.3f}"
    )
    print(
        f"  Wave Fano (1s/5s): Emp={gof_wave['fano_factor']['empirical']['1.0']:.2f}/{gof_wave['fano_factor']['empirical']['5.0']:.2f} | "
        f"Hawkes={gof_wave['fano_factor']['hawkes_mc']['1.0']['mean']:.2f}/{gof_wave['fano_factor']['hawkes_mc']['5.0']['mean']:.2f} | "
        f"Poisson={gof_wave['fano_factor']['poisson_mc']['1.0']['mean']:.2f}/{gof_wave['fano_factor']['poisson_mc']['5.0']['mean']:.2f}"
    )


if __name__ == "__main__":
    main()
