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


def plot_exp5(exp5: dict[str, Any], out_path: Path) -> None:
    """Exp 5: Real Deribit BTC-PERPETUAL Hawkes calibration GOF & 5-policy evaluation."""
    mle = exp5["hawkes_mle"]
    gof = exp5["goodness_of_fit"]
    tr = gof["time_rescaling"]
    qq = tr["qq_exp1"]
    acf = gof["sign_acf"]
    fano = gof["fano_factor"]
    n_paths = exp5["n_paths"]

    fig, axes = plt.subplots(2, 2, figsize=(13.8, 9.4), constrained_layout=True)
    ax_qq, ax_acf, ax_fano, ax_pol = axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]

    # Panel A: Time-Rescaling Exp(1) Q-Q Plot
    th_q = np.array(qq["theoretical_exp1"], dtype=float)
    hq = np.array(qq["hawkes_empirical"], dtype=float)
    pq = np.array(qq["poisson_empirical"], dtype=float)
    q_lim = max(4.2, float(max(np.max(th_q), np.max(hq), np.max(pq))) * 1.05)

    ax_qq.plot([0.0, q_lim], [0.0, q_lim], color="#222222", linestyle="--", linewidth=1.2, label="Exact Exp(1) diagonal")
    ax_qq.plot(
        th_q,
        pq,
        marker="^",
        markersize=4.0,
        linewidth=1.9,
        color="#c0392b",
        alpha=0.88,
        label=(
            f"Poisson null (D={tr['poisson']['total']['ks_stat']:.3f}, "
            f"p={tr['poisson']['total']['p_value']:.1e})"
        ),
    )
    ax_qq.plot(
        th_q,
        hq,
        marker="o",
        markersize=4.0,
        linewidth=2.1,
        color="#1b4f72",
        label=(
            f"Fitted Hawkes (D={tr['hawkes']['total']['ks_stat']:.3f}, "
            f"buy p={tr['hawkes']['buy']['p_value']:.2f}, sell p={tr['hawkes']['sell']['p_value']:.2f})"
        ),
    )
    ax_qq.set_xlim(0.0, q_lim)
    ax_qq.set_ylim(0.0, q_lim)
    ax_qq.set_xlabel("Theoretical Exp(1) Quantiles")
    ax_qq.set_ylabel("Empirical Compensator Increment Quantiles ΔΛ")
    coal_ms = float(exp5.get("coalesce_ms", 0.0))
    ax_qq.set_title(f"A. Time-Rescaling Theorem Q–Q Check (BTC-PERP {coal_ms:g}ms Waves)")
    ax_qq.legend(loc="upper left", fontsize=8.4)
    callout = (
        f"N = {mle['n_events']} waves ({mle['horizon_s']:.0f}s)\n"
        f"μ_b={mle['mu_buy']:.2f}, μ_s={mle['mu_sell']:.2f} /s\n"
        f"α_s={mle['alpha_self']:.2f}, α_c={mle['alpha_cross']:.2f}, β={mle['beta']:.2f}\n"
        f"ρ = {mle['branching_ratio_rho']:.3f} | ΔLL = +{mle['delta_log_likelihood']:.1f}"
    )
    ax_qq.text(
        0.97,
        0.05,
        callout,
        transform=ax_qq.transAxes,
        ha="right",
        va="bottom",
        fontsize=8.2,
        family="monospace",
        bbox={"boxstyle": "round,pad=0.38", "facecolor": "#f8f9fa", "edgecolor": "#adb5bd", "alpha": 0.94},
    )

    # Panel B: Trade-Sign Autocorrelation (Empirical vs Hawkes MC vs Poisson)
    lags = [int(k) for k in acf["lags"]]
    x_lag = np.arange(len(lags))
    emp_acf = np.array([acf["empirical"][str(k)] for k in lags])
    h_acf_m = np.array([acf["hawkes_mc"][str(k)]["mean"] for k in lags])
    h_acf_lo = np.array([acf["hawkes_mc"][str(k)]["p05"] for k in lags])
    h_acf_hi = np.array([acf["hawkes_mc"][str(k)]["p95"] for k in lags])
    p_acf_m = np.array([acf["poisson_mc"][str(k)]["mean"] for k in lags])

    ax_acf.fill_between(x_lag, h_acf_lo, h_acf_hi, color="#1b4f72", alpha=0.18, label="Hawkes MC 90% band")
    ax_acf.plot(x_lag, h_acf_m, marker="s", markersize=6.0, linewidth=2.0, color="#1b4f72", label="Fitted Hawkes MC mean")
    ax_acf.plot(x_lag, p_acf_m, marker="^", markersize=5.5, linewidth=1.6, linestyle="--", color="#c0392b", label="Rate-matched Poisson")
    ax_acf.plot(
        x_lag,
        emp_acf,
        marker="o",
        markersize=7.2,
        linewidth=2.2,
        color="#e67e22",
        markeredgecolor="#222222",
        markeredgewidth=0.7,
        label="Empirical Deribit BTC-PERP",
        zorder=5,
    )
    ax_acf.axhline(0.0, color="#333333", linewidth=0.9, linestyle=":")
    ax_acf.set_xticks(x_lag)
    ax_acf.set_xticklabels([f"Lag {k}" for k in lags])
    ax_acf.set_ylabel("Aggressive Trade-Sign Autocorrelation")
    ax_acf.set_xlabel("Event Lag")
    ax_acf.set_title("B. Trade-Sign Persistence: Empirical vs Hawkes vs Poisson")
    ax_acf.legend(loc="upper right", fontsize=8.4)

    # Panel C: Multi-Horizon Fano Overdispersion Factor
    bws = [float(b) for b in fano["bin_widths_s"]]
    x_bw = np.arange(len(bws))
    emp_f = np.array([fano["empirical"][str(b)] for b in bws])
    h_fm = np.array([fano["hawkes_mc"][str(b)]["mean"] for b in bws])
    h_flo = np.array([fano["hawkes_mc"][str(b)]["p05"] for b in bws])
    h_fhi = np.array([fano["hawkes_mc"][str(b)]["p95"] for b in bws])
    p_fm = np.array([fano["poisson_mc"][str(b)]["mean"] for b in bws])

    ax_fano.fill_between(x_bw, h_flo, h_fhi, color="#1b4f72", alpha=0.18, label="Hawkes MC 90% band")
    ax_fano.plot(x_bw, h_fm, marker="s", markersize=6.0, linewidth=2.0, color="#1b4f72", label="Fitted Hawkes MC mean")
    ax_fano.plot(x_bw, p_fm, marker="^", markersize=5.5, linewidth=1.6, linestyle="--", color="#c0392b", label="Rate-matched Poisson (≈1.0)")
    ax_fano.plot(
        x_bw,
        emp_f,
        marker="o",
        markersize=7.2,
        linewidth=2.2,
        color="#e67e22",
        markeredgecolor="#222222",
        markeredgewidth=0.7,
        label="Empirical Deribit BTC-PERP",
        zorder=5,
    )
    ax_fano.axhline(1.0, color="#444444", linewidth=0.9, linestyle=":")
    ax_fano.set_xticks(x_bw)
    ax_fano.set_xticklabels([f"{b:g}s" for b in bws])
    ax_fano.set_xlabel("Count Bin Width Δt")
    ax_fano.set_ylabel("Fano Factor  Var(N) / E[N]")
    ax_fano.set_title("C. Count Overdispersion Across Time Scales")
    ax_fano.set_ylim(0.5, float(max(np.max(emp_f), np.max(h_fhi))) * 1.18)
    ax_fano.legend(loc="upper left", fontsize=8.4)

    # Panel D: All 5 Policies on Real BTC-PERP Hawkes vs Rate-Matched Poisson
    policies = list(exp5["policies_calibrated_hawkes"].keys())
    labels = [POLICY_LABELS[p] for p in policies]
    x_p = np.arange(len(policies))
    sh_h = np.array([exp5["policies_calibrated_hawkes"][p]["annualized_sharpe"] for p in policies])
    sh_p = np.array([exp5["policies_rate_matched_poisson"][p]["annualized_sharpe"] for p in policies])
    net5_h = [exp5["policies_calibrated_hawkes"][p]["net_edge_5s_ticks"] for p in policies]

    w = 0.34
    b_p = ax_pol.bar(
        x_p - w / 2.0 - 0.02,
        sh_p,
        width=w,
        color="#95a5a6",
        edgecolor="#222222",
        linewidth=0.75,
        label="Rate-Matched Poisson Counterfactual",
        zorder=3,
    )
    b_h = ax_pol.bar(
        x_p + w / 2.0 + 0.02,
        sh_h,
        width=w,
        color=[POLICY_COLORS[p] for p in policies],
        edgecolor="#222222",
        linewidth=0.75,
        label="Calibrated Real BTC-PERP Hawkes",
        zorder=4,
    )
    ax_pol.axhline(0.0, color="#222222", linewidth=1.0, zorder=2)

    s_min = float(min(np.min(sh_h), np.min(sh_p)))
    s_max = float(max(np.max(sh_h), np.max(sh_p)))
    s_span = max(10.0, s_max - s_min)
    ax_pol.set_ylim(s_min - 0.22 * s_span, s_max + 0.25 * s_span)

    for bar, val, n5 in zip(b_h, sh_h, net5_h, strict=True):
        if val >= 0.0:
            ax_pol.text(
                bar.get_x() + bar.get_width() / 2.0,
                val + 0.025 * s_span,
                f"{val:+.1f}\n({n5:+.2f}t)",
                ha="center",
                va="bottom",
                fontsize=7.0,
                fontweight="bold",
                color="#1f2933",
            )
        else:
            ax_pol.text(
                bar.get_x() + bar.get_width() / 2.0,
                val - 0.025 * s_span,
                f"{val:+.1f}\n({n5:+.2f}t)",
                ha="center",
                va="top",
                fontsize=7.0,
                fontweight="bold",
                color="#7b241c",
            )
    for bar, val in zip(b_p, sh_p, strict=True):
        if val >= 0.0:
            ax_pol.text(
                bar.get_x() + bar.get_width() / 2.0,
                val + 0.02 * s_span,
                f"{val:+.1f}",
                ha="center",
                va="bottom",
                fontsize=7.3,
                color="#555555",
            )
        else:
            ax_pol.text(
                bar.get_x() + bar.get_width() / 2.0,
                val - 0.025 * s_span,
                f"{val:+.1f}",
                ha="center",
                va="top",
                fontsize=7.3,
                color="#555555",
            )

    ax_pol.set_xticks(x_p)
    ax_pol.set_xticklabels(labels)
    ax_pol.set_ylabel("Annualized Sharpe Ratio (ticks/lot Net 5s in parens)")
    ax_pol.set_title(f"D. Policy Sharpe: Real BTC-PERP Hawkes vs Poisson (n = {n_paths})")
    ax_pol.legend(loc="lower right", fontsize=8.3)

    fig.suptitle(
        f"Experiment 5: Real Deribit {exp5['instrument']} Bivariate Hawkes Calibration & Policy Evaluation",
        fontsize=13.8,
        fontweight="bold",
    )
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_exp6(exp6: dict[str, Any], out_path: Path) -> None:
    """Exp 6: Queue-Position & Quote-Age Toxicity Paradox across naive, AS, and queue-aware policies."""
    policies = exp6["policies_compared"]
    n_paths = exp6["n_paths"]
    pretty = {
        "naive-fixed": "Naive Fixed",
        "as-textbook": "AS Textbook",
        "queue-aware-full": "Queue-Aware Full",
    }
    markers = {"naive-fixed": "o", "as-textbook": "s", "queue-aware-full": "D"}

    fig, axes = plt.subplots(2, 2, figsize=(13.8, 9.4), constrained_layout=True)
    ax_init, ax_age, ax_2x2, ax_share = axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]

    # Panel A: Net 5s Edge vs Initial Queue Position at Placement
    init_labels = [b["label"] for b in exp6["policies"][policies[0]]["queue_toxicity"]["by_initial_q_ahead"]]
    x_init = np.arange(len(init_labels))
    ymin_a, ymax_a = 0.0, 0.0
    for pname in policies:
        rows = exp6["policies"][pname]["queue_toxicity"]["by_initial_q_ahead"]
        y = np.array([r["net_edge_5s_ticks"] for r in rows])
        ci = np.array([r["net_edge_5s_ci95"] for r in rows])
        ymin_a = min(ymin_a, float(np.min(y - ci)))
        ymax_a = max(ymax_a, float(np.max(y + ci)))
        ax_init.errorbar(
            x_init,
            y,
            yerr=ci,
            marker=markers[pname],
            markersize=6.8,
            linewidth=2.2,
            capsize=4,
            color=POLICY_COLORS[pname],
            label=pretty[pname],
            zorder=4,
        )
    ax_init.axhline(0.0, color="#222222", linewidth=1.0, linestyle=":")
    span_a = max(0.3, ymax_a - ymin_a)
    ax_init.set_ylim(ymin_a - 0.18 * span_a, ymax_a + 0.30 * span_a)
    ax_init.axvspan(-0.35, 0.35, color="#e74c3c", alpha=0.07, zorder=1)
    ax_init.axvspan(2.65, 3.35, color="#8e44ad", alpha=0.07, zorder=1)
    ax_init.text(
        -0.30,
        ymax_a + 0.25 * span_a,
        "Falling-Knife Trap\n(thin attacked book)",
        fontsize=8.1,
        fontweight="bold",
        color="#922b21",
        ha="left",
        va="top",
    )
    ax_init.text(
        3.30,
        ymax_a + 0.25 * span_a,
        "Back-of-Queue\nAdverse Selection",
        fontsize=8.1,
        fontweight="bold",
        color="#5b2c6f",
        ha="right",
        va="top",
    )
    ax_init.set_xticks(x_init)
    ax_init.set_xticklabels(init_labels)
    ax_init.set_xlabel("Initial Queue Ahead at Placement (lots)")
    ax_init.set_ylabel("Net 5s Edge = Gross Spread + MO(5s) (ticks / lot)")
    ax_init.set_title("A. Net 5s Edge vs Initial Queue Position (Inverted-U Paradox)")
    ax_init.legend(loc="lower center", ncol=3, fontsize=8.4)

    # Panel B: 5s Markout (solid) & Toxic Sweep Share (annotated) vs Quote Age at Fill
    age_labels = [b["label"] for b in exp6["policies"][policies[0]]["queue_toxicity"]["by_quote_age"]]
    x_age = np.arange(len(age_labels))
    ymin_b, ymax_b = 0.0, -0.1
    for pname in policies:
        rows = exp6["policies"][pname]["queue_toxicity"]["by_quote_age"]
        mo5 = np.array([r["markout_5s_ticks"] for r in rows])
        ci = np.array([r["markout_5s_ci95"] for r in rows])
        tox = [r["toxic_sweep_pct"] for r in rows]
        ymin_b = min(ymin_b, float(np.min(mo5 - ci)))
        ymax_b = max(ymax_b, float(np.max(mo5 + ci)))
        ax_age.errorbar(
            x_age,
            mo5,
            yerr=ci,
            marker=markers[pname],
            markersize=6.8,
            linewidth=2.2,
            capsize=4,
            color=POLICY_COLORS[pname],
            label=pretty[pname],
            zorder=4,
        )
        # Annotate toxic sweep % on Fresh (<0.25s) and Stale (3s+) endpoints
        if pname in ("naive-fixed", "queue-aware-full"):
            if pname == "queue-aware-full":
                ax_age.text(
                    x_age[0],
                    mo5[0] + ci[0] + 0.065,
                    f"{tox[0]:.0f}% tox",
                    ha="center",
                    va="bottom",
                    fontsize=8.0,
                    fontweight="bold",
                    color=POLICY_COLORS[pname],
                )
                ax_age.text(
                    x_age[-1],
                    mo5[-1] + ci[-1] + 0.03,
                    f"{tox[-1]:.0f}% tox",
                    ha="center",
                    va="bottom",
                    fontsize=8.0,
                    fontweight="bold",
                    color=POLICY_COLORS[pname],
                )
            else:
                ax_age.text(
                    x_age[0],
                    mo5[0] - ci[0] - 0.035,
                    f"{tox[0]:.0f}% tox",
                    ha="center",
                    va="top",
                    fontsize=8.0,
                    fontweight="bold",
                    color=POLICY_COLORS[pname],
                )
                ax_age.text(
                    x_age[-1],
                    mo5[-1] - ci[-1] - 0.195,
                    f"{tox[-1]:.0f}% tox (naive)",
                    ha="right",
                    va="top",
                    fontsize=7.8,
                    fontweight="bold",
                    color=POLICY_COLORS[pname],
                )

    ax_age.axhline(-0.55, color="#7f8c8d", linewidth=1.1, linestyle="--", label="Approx. −Gross Spread (~−0.55t)")
    ax_age.set_ylim(ymin_b - 0.18, max(0.0, ymax_b + 0.16))
    ax_age.set_xticks(x_age)
    ax_age.set_xticklabels(age_labels)
    ax_age.set_xlabel("Resting Quote Age at Fill")
    ax_age.set_ylabel("5s Post-Fill Markout (ticks / lot)")
    ax_age.set_title("B. Instant-Fill Pick-Off (<0.25s) vs Seasoned Queue Survival")
    ax_age.legend(loc="lower right", fontsize=8.3)

    # Panel C: 2x2 Paradox — Front vs Back under Calm vs Stressed (Adverse OBI / Hawkes Burst)
    reg_labels = [b["label"] for b in exp6["policies"][policies[0]]["queue_toxicity"]["by_queue_x_regime"]]
    x_reg = np.arange(len(reg_labels))
    w = 0.25
    offsets = np.linspace(-w, w, len(policies))
    all_lo_c = []
    all_hi_c = []
    for off, pname in zip(offsets, policies, strict=True):
        rows = exp6["policies"][pname]["queue_toxicity"]["by_queue_x_regime"]
        vals = np.array([r["net_edge_5s_ticks"] for r in rows])
        cis = np.array([r["net_edge_5s_ci95"] for r in rows])
        all_lo_c.append(vals - cis)
        all_hi_c.append(vals + cis)
        bars = ax_2x2.bar(
            x_reg + off,
            vals,
            width=w * 0.92,
            yerr=cis,
            capsize=3,
            color=POLICY_COLORS[pname],
            edgecolor="#222222",
            linewidth=0.7,
            label=pretty[pname],
            zorder=3,
        )
        for bar, v, err in zip(bars, vals, cis, strict=True):
            y_txt = (v + err + 0.022) if v >= 0 else (v - err - 0.024)
            ax_2x2.text(
                bar.get_x() + bar.get_width() / 2.0,
                y_txt,
                f"{v:+.2f}",
                ha="center",
                va="bottom" if v >= 0 else "top",
                fontsize=7.3,
                fontweight="bold",
                color="#1f2933",
            )

    c_lo = float(np.min(np.concatenate(all_lo_c)))
    c_hi = float(np.max(np.concatenate(all_hi_c)))
    c_span = max(0.5, c_hi - c_lo)
    ax_2x2.set_ylim(c_lo - 0.16 * c_span, c_hi + 0.16 * c_span)
    ax_2x2.axhline(0.0, color="#222222", linewidth=1.0, zorder=2)
    ax_2x2.set_xticks(x_reg)
    ax_2x2.set_xticklabels([lbl.replace(" | ", "\n") for lbl in reg_labels])
    ax_2x2.set_ylabel("Net 5s Edge (ticks / lot)")
    ax_2x2.set_title("C. When Front-of-Queue Turns Toxic: Calm vs Stressed Flow")
    ax_2x2.legend(loc="lower right", fontsize=8.3)

    # Panel D: Share of Total Fills Landing in Each Queue x Regime Cell (How Pulls Cut Toxicity)
    x_pol = np.arange(len(policies))
    regime_colors = {
        "Front | Calm": "#27ae60",
        "Back | Calm": "#5dade2",
        "Front | Stressed": "#c0392b",
        "Back | Stressed": "#8e44ad",
    }
    regime_keys = ["Front | Calm", "Back | Calm", "Front | Stressed", "Back | Stressed"]
    w_d = 0.19
    off_d = np.linspace(-1.5 * w_d, 1.5 * w_d, len(regime_keys))
    max_pct = 0.0
    for off, rkey in zip(off_d, regime_keys, strict=True):
        pcts = []
        for pname in policies:
            rows_map = {
                r["label"]: r["fill_share_pct"]
                for r in exp6["policies"][pname]["queue_toxicity"]["by_queue_x_regime"]
            }
            pcts.append(rows_map[rkey])
        arr = np.array(pcts)
        max_pct = max(max_pct, float(np.max(arr)))
        bars = ax_share.bar(
            x_pol + off,
            arr,
            width=w_d * 0.92,
            color=regime_colors[rkey],
            edgecolor="#222222",
            linewidth=0.65,
            label=rkey,
            zorder=3,
        )
        for bar, pct in zip(bars, arr, strict=True):
            ax_share.text(
                bar.get_x() + bar.get_width() / 2.0,
                pct + 0.9,
                f"{pct:.1f}%",
                ha="center",
                va="bottom",
                fontsize=7.5,
                fontweight="bold",
                color="#1f2933",
            )

    ax_share.set_ylim(0.0, max_pct * 1.24)
    ax_share.set_xticks(x_pol)
    ax_share.set_xticklabels([pretty[p] for p in policies])
    ax_share.set_ylabel("Share of All Maker Fills (%)")
    ax_share.set_title("D. Defensive OBI/Hawkes Pulls Halve Stressed Front-of-Queue Fills")
    ax_share.legend(loc="upper right", ncol=2, fontsize=8.2)

    tot_fills = sum(exp6["policies"][p]["queue_toxicity"]["overall"]["n_fills"] for p in policies)
    fig.suptitle(
        f"Experiment 6: The Queue-Position & Quote-Age Toxicity Paradox ({tot_fills:,} fills, n = {n_paths} CRN paths)",
        fontsize=13.8,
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
    generated = 0
    if (args.results_dir / "exp1.json").exists():
        plot_exp1(_load_json(args.results_dir / "exp1.json"), args.figures_dir / "fig1_naive_lob_trap.png")
        generated += 1
    if (args.results_dir / "exp2.json").exists():
        plot_exp2(
            _load_json(args.results_dir / "exp2.json"),
            args.figures_dir / "fig2_cancel_vs_queue_tradeoff.png",
        )
        generated += 1
    if (args.results_dir / "exp3.json").exists():
        plot_exp3(
            _load_json(args.results_dir / "exp3.json"),
            args.figures_dir / "fig3_latency_markout_curve.png",
        )
        generated += 1
    if (args.results_dir / "exp4.json").exists():
        plot_exp4(
            _load_json(args.results_dir / "exp4.json"),
            args.figures_dir / "fig4_hawkes_clustering_stress.png",
        )
        generated += 1
    if (args.results_dir / "exp5.json").exists():
        plot_exp5(
            _load_json(args.results_dir / "exp5.json"),
            args.figures_dir / "fig5_real_btc_hawkes.png",
        )
        generated += 1
    if (args.results_dir / "exp6.json").exists():
        plot_exp6(
            _load_json(args.results_dir / "exp6.json"),
            args.figures_dir / "fig6_queue_toxicity_paradox.png",
        )
        generated += 1
    print(f"Saved {generated} publication figures (300 DPI) to {args.figures_dir}")


if __name__ == "__main__":
    main()
