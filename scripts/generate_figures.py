"""Generate 300 DPI publication-grade figures from serialized queue-mm experiment JSONs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

# Clean publication styling
mpl.rcParams.update(
    {
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "font.family": "DejaVu Sans",
        "font.size": 10.5,
        "axes.titlesize": 12.0,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.28,
        "grid.linestyle": "--",
        "legend.frameon": True,
        "legend.framealpha": 0.92,
        "legend.edgecolor": "#cccccc",
        "legend.fontsize": 9.2,
    }
)

POLICY_LABELS: dict[str, str] = {
    "naive-fixed": "Naive\nFixed",
    "as-textbook": "AS\nTextbook",
    "obi-skew": "OBI\nSkew",
    "hawkes-toxic": "Hawkes\nToxic",
    "queue-aware-full": "Queue-Aware\nFull",
}

POLICY_COLORS: dict[str, str] = {
    "naive-fixed": "#c0392b",
    "as-textbook": "#d35400",
    "obi-skew": "#2980b9",
    "hawkes-toxic": "#16a085",
    "queue-aware-full": "#1b4f72",
}


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def plot_exp1(exp1: dict[str, Any], out_path: Path) -> None:
    """Exp 1: Policy Sharpe/P&L comparison + exact 4-term P&L attribution decomposition."""
    policies = list(exp1["policies"].keys())
    labels = [POLICY_LABELS[p] for p in policies]
    colors = [POLICY_COLORS[p] for p in policies]
    n_paths = exp1["n_paths"]

    pnls = np.array([exp1["policies"][p]["pnl_mean"] for p in policies])
    ci95 = np.array([exp1["policies"][p]["pnl_ci95"] for p in policies])
    sharpes = [exp1["policies"][p]["annualized_sharpe"] for p in policies]
    losses = [exp1["policies"][p]["pct_losing_sessions"] for p in policies]

    spreads = np.array([exp1["policies"][p]["gross_spread_mean"] for p in policies])
    adv5 = np.array([exp1["policies"][p]["adverse_selection_5s_mean"] for p in policies])
    drift = np.array([exp1["policies"][p]["inventory_drift_mtm_5s_mean"] for p in policies])
    fees = np.array([exp1["policies"][p]["net_fees_mean"] for p in policies])

    x = np.arange(len(policies))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.4), constrained_layout=True)

    # Panel A: Mean Session P&L with 95% CI + Sharpe / % Losing annotations
    bars = ax1.bar(x, pnls, width=0.58, color=colors, edgecolor="#222222", linewidth=0.8, zorder=3)
    ax1.errorbar(
        x, pnls, yerr=ci95, fmt="none", ecolor="#111111", elinewidth=1.3, capsize=4, zorder=4
    )
    ax1.axhline(0.0, color="#222222", linewidth=1.0, zorder=2)

    y_min = float(np.min(pnls - ci95))
    y_max = float(np.max(pnls + ci95))
    y_span = max(0.15, y_max - y_min)
    ax1.set_ylim(y_min - 0.24 * y_span, y_max + 0.26 * y_span)

    for idx, (bar, val, err, sh, loss_pct) in enumerate(
        zip(bars, pnls, ci95, sharpes, losses, strict=True)
    ):
        txt = f"Sh {sh:+.1f}\n{loss_pct:.0f}% loss"
        if val >= 0.0:
            y_pos = val + err + 0.03 * y_span
            va = "bottom"
        else:
            y_pos = val - err - 0.03 * y_span
            va = "top"
        ax1.text(
            bar.get_x() + bar.get_width() / 2.0,
            y_pos,
            txt,
            ha="center",
            va=va,
            fontsize=8.6,
            fontweight="bold",
            color="#1f2933",
        )
        _ = idx

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_ylabel("Mean Session P&L ($ / session)")
    ax1.set_title(f"A. Session P&L, Sharpe & Loss Rate (n = {n_paths} paths)")

    # Panel B: Exact 4-Term P&L Attribution Decomposition
    w = 0.20
    ax2.bar(x - 1.5 * w, spreads, width=w, label="Gross Spread Capture", color="#27ae60", zorder=3)
    ax2.bar(x - 0.5 * w, adv5, width=w, label="Adverse Selection (5s)", color="#e74c3c", zorder=3)
    ax2.bar(x + 0.5 * w, drift, width=w, label="Inventory Drift MTM", color="#f39c12", zorder=3)
    ax2.bar(x + 1.5 * w, fees, width=w, label="Net Fees / Rebates", color="#8e44ad", zorder=3)
    ax2.scatter(
        x,
        pnls,
        marker="D",
        s=58,
        color="#111111",
        zorder=5,
        label="Exact Total P&L (sum = exact)",
    )
    ax2.axhline(0.0, color="#222222", linewidth=1.0, zorder=2)

    all_vals = np.concatenate([spreads, adv5, drift, fees, pnls])
    b_min, b_max = float(np.min(all_vals)), float(np.max(all_vals))
    b_span = max(0.2, b_max - b_min)
    ax2.set_ylim(b_min - 0.14 * b_span, b_max + 0.22 * b_span)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels)
    ax2.set_ylabel("P&L Attribution Component ($ / session)")
    ax2.set_title("B. Exact P&L Conservation Decomposition (err < 1e-12)")
    ax2.legend(loc="upper right", ncol=2)

    fig.suptitle(
        "Experiment 1: Curing the Naive-LOB Trap under Hawkes Flow & Informed Sweeps",
        fontsize=13.5,
        fontweight="bold",
    )
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_exp2(exp2: dict[str, Any], out_path: Path) -> None:
    """Exp 2: Cancel-vs-Queue-Priority tradeoff across re-quote hysteresis h."""
    rows = exp2["sweep"]
    n_paths = exp2["n_paths"]
    hs = np.array([r["hysteresis_ticks"] for r in rows], dtype=float)
    pnls = np.array([r["pnl_mean"] for r in rows], dtype=float)
    ci95 = np.array([r["pnl_ci95"] for r in rows], dtype=float)
    sharpes = np.array([r["annualized_sharpe"] for r in rows], dtype=float)
    benign = np.array([r["benign_volume_mean"] for r in rows], dtype=float)
    ben_ci = np.array([r["benign_volume_ci95"] for r in rows], dtype=float)
    tox_pct = np.array([r["toxic_fill_pct_mean"] for r in rows], dtype=float)
    tox_ci = np.array([r["toxic_fill_pct_ci95"] for r in rows], dtype=float)
    crs = np.array([r["cancel_replace_mean"] for r in rows], dtype=float)

    x_idx = np.arange(len(hs))
    x_labels = [f"{h:.2f}" for h in hs]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.2), constrained_layout=True)

    # Panel A: Non-monotonic P&L & Sharpe hump
    ax1.fill_between(x_idx, pnls - ci95, pnls + ci95, color="#1b4f72", alpha=0.18, zorder=2)
    ax1.plot(
        x_idx,
        pnls,
        marker="o",
        markersize=7.5,
        linewidth=2.3,
        color="#1b4f72",
        label="Mean Session P&L (±95% CI)",
        zorder=4,
    )
    ax1.axhline(0.0, color="#444444", linewidth=1.0, linestyle=":", zorder=2)

    best_i = int(np.argmax(pnls))
    ax1.scatter(
        [x_idx[best_i]],
        [pnls[best_i]],
        marker="*",
        s=220,
        color="#e67e22",
        edgecolor="#111111",
        linewidth=0.9,
        zorder=6,
        label=f"Optimum (h = {hs[best_i]:.2f} ticks)",
    )

    y_min = float(np.min(pnls - ci95))
    y_max = float(np.max(pnls + ci95))
    y_span = max(0.05, y_max - y_min)
    ax1.set_ylim(y_min - 0.28 * y_span, y_max + 0.42 * y_span)

    for i, (val, err, sh) in enumerate(zip(pnls, ci95, sharpes, strict=True)):
        offset = (err + 0.045 * y_span) if val >= 0 else -(err + 0.055 * y_span)
        va = "bottom" if val >= 0 else "top"
        ax1.text(
            x_idx[i],
            val + offset,
            f"Sh {sh:+.1f}",
            ha="center",
            va=va,
            fontsize=8.8,
            fontweight="bold",
            color="#1b4f72",
        )

    last_x = len(hs) - 1
    ax1.axvspan(-0.35, 0.35, color="#e74c3c", alpha=0.07, zorder=1)
    ax1.axvspan(last_x - 0.35, last_x + 0.35, color="#8e44ad", alpha=0.07, zorder=1)
    ax1.text(
        -0.28,
        y_max + 0.37 * y_span,
        "Queue Churn Trap\n(back-of-queue resets)",
        fontsize=8.3,
        fontweight="bold",
        color="#922b21",
        ha="left",
        va="top",
    )
    ax1.text(
        last_x + 0.28,
        y_max + 0.37 * y_span,
        "Stale-Quote Pick-Off\n(slow to retreat)",
        fontsize=8.3,
        fontweight="bold",
        color="#5b2c6f",
        ha="right",
        va="top",
    )

    ax1.set_xticks(x_idx)
    ax1.set_xticklabels(x_labels)
    ax1.set_xlabel("Re-Quote Hysteresis h (ticks)")
    ax1.set_ylabel("Mean Session P&L ($ / session)")
    ax1.set_title(f"A. Non-Monotonic Hysteresis Hump (n = {n_paths} paths)")
    ax1.legend(loc="lower left")

    # Panel B: Benign Volume vs Toxic Fill Share (%) + Cancel/Replace annotations
    color_ben = "#27ae60"
    color_tox = "#c0392b"
    l1 = ax2.errorbar(
        x_idx,
        benign,
        yerr=ben_ci,
        marker="s",
        markersize=6.5,
        linewidth=2.1,
        capsize=4,
        color=color_ben,
        label="Benign Fill Volume (lots)",
        zorder=4,
    )
    ax2.set_xlabel("Re-Quote Hysteresis h (ticks)")
    ax2.set_ylabel("Benign Fill Volume (lots / session)", color=color_ben)
    ax2.tick_params(axis="y", labelcolor=color_ben)
    ax2.set_xticks(x_idx)
    ax2.set_xticklabels(x_labels)

    b_lo, b_hi = float(np.min(benign - ben_ci)), float(np.max(benign + ben_ci))
    b_sp = max(4.0, b_hi - b_lo)
    ax2.set_ylim(b_lo - 0.25 * b_sp, b_hi + 0.30 * b_sp)

    for i, (bv, cr) in enumerate(zip(benign, crs, strict=True)):
        ax2.text(
            x_idx[i],
            bv - ben_ci[i] - 0.09 * b_sp,
            f"CR={cr:.0f}",
            ha="center",
            va="top",
            fontsize=8.2,
            color="#1e8449",
        )

    ax2r = ax2.twinx()
    ax2r.spines["top"].set_visible(False)
    ax2r.grid(False)
    l2 = ax2r.errorbar(
        x_idx,
        tox_pct,
        yerr=tox_ci,
        marker="^",
        markersize=7.0,
        linewidth=2.1,
        linestyle="--",
        capsize=4,
        color=color_tox,
        label="Toxic Sweep Fill Share (%)",
        zorder=5,
    )
    ax2r.set_ylabel("Toxic Sweep Fill Share (%)", color=color_tox)
    ax2r.tick_params(axis="y", labelcolor=color_tox)
    t_lo, t_hi = float(np.min(tox_pct - tox_ci)), float(np.max(tox_pct + tox_ci))
    t_sp = max(3.0, t_hi - t_lo)
    ax2r.set_ylim(t_lo - 0.18 * t_sp, t_hi + 0.24 * t_sp)

    handles = [l1, l2]
    ax2.legend(handles, [h.get_label() for h in handles], loc="upper left")
    ax2.set_title("B. Fill Quality & Cancel/Replace Churn vs Hysteresis")

    fig.suptitle(
        "Experiment 2: The Cancel-vs-Queue-Priority Dilemma on a FIFO Limit Order Book",
        fontsize=13.5,
        fontweight="bold",
    )
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_exp3(exp3: dict[str, Any], out_path: Path) -> None:
    """Exp 3: Post-fill markout curves (0..30s) and Sharpe decay across maker latency."""
    rows = exp3["sweep"]
    n_paths = exp3["n_paths"]
    horizons = [float(h) for h in exp3["horizons_s"]]
    latencies = [int(r["latency_ms"]) for r in rows]

    # Plot on clean symlog-like transformed x coordinates so 0..1s and 1..30s are both clear
    x_ticks_h = [0.0, 0.25, 1.0, 5.0, 15.0, 30.0]

    def _xform(t_arr: np.ndarray) -> np.ndarray:
        return np.log1p(t_arr * 2.0)

    x_h = _xform(np.array(horizons))
    cmap = plt.get_cmap("viridis_r")
    palette = [cmap(v) for v in np.linspace(0.08, 0.92, len(rows))]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.2), constrained_layout=True)

    # Panel A: Post-fill markout curves t = 0..30s
    mean_gross_half = float(np.mean([r["gross_spread_per_lot_ticks"] for r in rows]))
    min_mo = 0.0
    for row, col in zip(rows, palette, strict=True):
        lat = row["latency_ms"]
        mo = np.array([row["markout_curve_ticks"][str(h)]["mean"] for h in horizons])
        ci = np.array([row["markout_curve_ticks"][str(h)]["ci95"] for h in horizons])
        min_mo = min(min_mo, float(np.min(mo - ci)))
        ax1.plot(x_h, mo, marker="o", markersize=4.5, linewidth=2.0, color=col, label=f"{lat} ms")
        ax1.fill_between(x_h, mo - ci, mo + ci, color=col, alpha=0.10)

    ax1.axhline(0.0, color="#222222", linewidth=0.9, linestyle="-")
    ax1.axhline(
        -mean_gross_half,
        color="#c0392b",
        linewidth=1.3,
        linestyle="--",
        label=f"Break-even (−Gross Spread = −{mean_gross_half:.2f}t)",
    )
    ax1.set_ylim(min(min_mo, -mean_gross_half) - 0.12, 0.08)
    ax1.set_xticks(_xform(np.array(x_ticks_h)))
    ax1.set_xticklabels([f"{h:g}s" for h in x_ticks_h])
    ax1.set_xlabel("Post-Fill Markout Horizon τ (seconds, log-spaced)")
    ax1.set_ylabel("Volume-Weighted Markout (ticks / lot)")
    ax1.set_title(f"A. Post-Fill Adverse-Selection Markout Curves (n = {n_paths})")
    ax1.legend(loc="upper right", ncol=2, title="Maker Latency δ", title_fontsize=9.0, fontsize=8.4)

    # Panel B: Annualized Sharpe & Toxic Sweep Fill Share vs Maker Latency
    x_lat = np.arange(len(latencies))
    sharpes = np.array([r["annualized_sharpe"] for r in rows])
    pnls = np.array([r["pnl_mean"] for r in rows])
    pnl_ci = np.array([r["pnl_ci95"] for r in rows])
    tox_pct = np.array([r["toxic_fill_pct_mean"] for r in rows])

    bar_colors = ["#1b4f72" if s >= 0 else "#c0392b" for s in sharpes]
    bars = ax2.bar(
        x_lat, sharpes, width=0.55, color=bar_colors, edgecolor="#222222", linewidth=0.8, zorder=3
    )
    ax2.axhline(0.0, color="#222222", linewidth=1.0, zorder=2)

    s_min, s_max = float(np.min(sharpes)), float(np.max(sharpes))
    s_span = max(2.0, s_max - s_min)
    ax2.set_ylim(s_min - 0.22 * s_span, s_max + 0.24 * s_span)

    for bar, sh, tox, pnl, err in zip(bars, sharpes, tox_pct, pnls, pnl_ci, strict=True):
        _ = (pnl, err)
        lbl = f"{sh:+.1f}\n({tox:.0f}% tox)"
        if sh >= 0:
            ax2.text(
                bar.get_x() + bar.get_width() / 2.0,
                sh + 0.03 * s_span,
                lbl,
                ha="center",
                va="bottom",
                fontsize=8.4,
                fontweight="bold",
                color="#1f2933",
            )
        else:
            ax2.text(
                bar.get_x() + bar.get_width() / 2.0,
                sh - 0.03 * s_span,
                lbl,
                ha="center",
                va="top",
                fontsize=8.4,
                fontweight="bold",
                color="#7b241c",
            )

    ax2.set_xticks(x_lat)
    ax2.set_xticklabels([f"{m} ms" for m in latencies])
    ax2.set_xlabel("Maker Cancel / Replace Latency δ (ms)")
    ax2.set_ylabel("Annualized Sharpe Ratio")
    ax2.set_title("B. Sharpe Collapse & Toxic Fill Share vs Latency")

    fig.suptitle(
        "Experiment 3: Latency Toxicity — How Milliseconds Determine Who Gets Swept",
        fontsize=13.5,
        fontweight="bold",
    )
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_exp4(exp4: dict[str, Any], out_path: Path) -> None:
    """Exp 4: Hawkes clustering stress test at constant stationary order-arrival rate."""
    regimes = exp4["regimes"]
    n_paths = exp4["n_paths"]
    policies = exp4["policies_compared"]
    rhos = [r["rho"] for r in regimes]
    x = np.arange(len(rhos))
    x_labels = [
        f"ρ = {r['rho']:.1f}\n" + ("(Poisson)" if r["rho"] == 0.0 else f"(Fano={r['hawkes_diagnostics']['fano_factor_5s']:.1f})")
        for r in regimes
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.2), constrained_layout=True)

    markers = {"as-textbook": "o", "obi-skew": "s", "queue-aware-full": "D"}
    pretty = {
        "as-textbook": "AS Textbook (Poisson-calibrated)",
        "obi-skew": "OBI Skew",
        "queue-aware-full": "Queue-Aware Full",
    }

    # Panel A: Tail Inventory Risk (P99 Max |I_t| solid + Mean Inventory SD dashed)
    short = {
        "as-textbook": "AS Textbook",
        "obi-skew": "OBI Skew",
        "queue-aware-full": "Queue-Aware",
    }
    max_p99 = 0.0
    for pname in policies:
        p99 = np.array([r["policies"][pname]["max_abs_inv_p99"] for r in regimes])
        inv_sd = np.array([r["policies"][pname]["inventory_std_mean"] for r in regimes])
        max_p99 = max(max_p99, float(np.max(p99)))
        col = POLICY_COLORS[pname]
        ax1.plot(
            x,
            p99,
            marker=markers[pname],
            markersize=7.0,
            linewidth=2.2,
            color=col,
            label=f"{short[pname]} (P99 |I|)",
        )
        ax1.plot(
            x,
            inv_sd,
            marker=markers[pname],
            markersize=5.0,
            linewidth=1.5,
            linestyle="--",
            alpha=0.78,
            color=col,
            label=f"{short[pname]} (Inv SD)",
        )

    ax1.set_ylim(0.0, max(10.0, max_p99 * 1.42))
    ax1.set_xticks(x)
    ax1.set_xticklabels(x_labels)
    ax1.set_xlabel("Hawkes Branching Ratio ρ (fixed stationary rate λ̄ = 1.6/s/side)")
    ax1.set_ylabel("Inventory Exposure (lots)")
    ax1.set_title(f"A. Tail Inventory Risk vs Clustering (n = {n_paths} paths)")
    ax1.legend(loc="upper center", ncol=2, fontsize=8.4)

    # Panel B: 5% CVaR (Worst 5% Sessions) grouped bars across rho
    w = 0.25
    offsets = np.linspace(-w, w, len(policies))
    all_cvar = []
    for off, pname in zip(offsets, policies, strict=True):
        cvar = np.array([r["policies"][pname]["cvar_5pct"] for r in regimes])
        all_cvar.append(cvar)
        bars = ax2.bar(
            x + off,
            cvar,
            width=w * 0.92,
            color=POLICY_COLORS[pname],
            edgecolor="#222222",
            linewidth=0.7,
            label=pretty[pname],
            zorder=3,
        )
        for bar, val in zip(bars, cvar, strict=True):
            ax2.text(
                bar.get_x() + bar.get_width() / 2.0,
                val - 0.025,
                f"{val:.2f}",
                ha="center",
                va="top",
                fontsize=7.8,
                color="#1f2933",
            )

    min_cv = float(np.min(np.concatenate(all_cvar)))
    ax2.set_ylim(min_cv * 1.24, 0.08)
    ax2.axhline(0.0, color="#222222", linewidth=1.0, zorder=2)
    ax2.set_xticks(x)
    ax2.set_xticklabels(x_labels)
    ax2.set_xlabel("Hawkes Branching Ratio ρ (fixed stationary rate λ̄ = 1.6/s/side)")
    ax2.set_ylabel("5% Session CVaR ($ / session, lower = worse tail)")
    ax2.set_title("B. Worst-5% Tail Session Loss (CVaR) vs Clustering")
    ax2.legend(loc="lower left", fontsize=8.6)

    fig.suptitle(
        "Experiment 4: Hawkes Clustering Stress Test — Why Poisson LOB Models Understate Tail Risk",
        fontsize=13.5,
        fontweight="bold",
    )
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate 300 DPI queue-mm figures.")
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--figures-dir", type=Path, default=Path("results/figures"))
    args = parser.parse_args()

    args.figures_dir.mkdir(parents=True, exist_ok=True)
    plot_exp1(_load_json(args.results_dir / "exp1.json"), args.figures_dir / "fig1_naive_lob_trap.png")
    plot_exp2(
        _load_json(args.results_dir / "exp2.json"),
        args.figures_dir / "fig2_cancel_vs_queue_tradeoff.png",
    )
    plot_exp3(
        _load_json(args.results_dir / "exp3.json"),
        args.figures_dir / "fig3_latency_markout_curve.png",
    )
    plot_exp4(
        _load_json(args.results_dir / "exp4.json"),
        args.figures_dir / "fig4_hawkes_clustering_stress.png",
    )
    print(f"Saved 4 publication figures (300 DPI) to {args.figures_dir}")


if __name__ == "__main__":
    main()
