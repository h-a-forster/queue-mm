"""Tests for deterministic experiment runner and JSON summary schema."""

from __future__ import annotations

from pathlib import Path

from queue_mm.experiments import (
    derive_path_seeds,
    run_all_experiments,
    run_exp5_real_btc_hawkes,
    run_exp6_queue_toxicity_paradox,
)


def test_derive_path_seeds_deterministic() -> None:
    s1 = derive_path_seeds(12345, 20)
    s2 = derive_path_seeds(12345, 20)
    assert s1 == s2
    assert len(set(s1)) == 20


def test_run_all_experiments_smoke_and_conservation(tmp_path: Path) -> None:
    res = run_all_experiments(
        n_paths=3,
        master_seed=999,
        output_dir=tmp_path,
        use_multiprocessing=False,
    )
    assert set(res.keys()) == {"exp1", "exp2", "exp3", "exp4"}
    for name in ("exp1.json", "exp2.json", "exp3.json", "exp4.json"):
        assert (tmp_path / name).exists()

    # Check exact conservation across all policies in exp1
    for p_summary in res["exp1"]["policies"].values():
        assert p_summary["max_conservation_error"] < 1e-12
    for row in res["exp2"]["sweep"]:
        assert row["max_conservation_error"] < 1e-12
    for row in res["exp3"]["sweep"]:
        assert row["max_conservation_error"] < 1e-12
    for reg in res["exp4"]["regimes"]:
        for p_summary in reg["policies"].values():
            assert p_summary["max_conservation_error"] < 1e-12


def test_exp6_path_clustered_ci_accounts_for_within_path_correlation() -> None:
    """Path-clustered ratio SE must exceed naive i.i.d. fill SE when fills within a path correlate."""
    from queue_mm.accounting import FillDiagnostic
    from queue_mm.experiments import summarize_fill_queue_toxicity

    # 40 independent paths; each path has 20 identical fills (+1.0 on even paths, -1.0 on odd paths).
    # True path-level SE of mean is 1/sqrt(40) ~= 0.158 (CI95 ~= 0.310),
    # whereas naive i.i.d. SE across 800 pooled fills is 1/sqrt(800) ~= 0.035 (4.47x too narrow!).
    path_fills: list[list[FillDiagnostic]] = []
    for m in range(40):
        mo5 = 1.0 if (m % 2 == 0) else -1.0
        pf = [
            FillDiagnostic(
                time=float(k),
                side=1,
                qty=1,
                is_maker=True,
                is_toxic_sweep=False,
                in_hawkes_burst=False,
                q_ahead_at_place=2,
                level_depth_at_place=3,
                initial_queue_quantile=2.0 / 3.0,
                q_ahead_before_trade=0,
                q_behind_at_fill=0,
                quote_age_s=0.1,
                obi_before_trade=0.0,
                gross_spread_ticks=0.5,
                markout_1s_ticks=mo5,
                markout_5s_ticks=mo5,
                markout_30s_ticks=mo5,
                net_edge_5s_ticks=0.5 + mo5,
            )
            for k in range(20)
        ]
        path_fills.append(pf)

    flat = [f for pf in path_fills for f in pf]
    res_iid = summarize_fill_queue_toxicity(flat)
    res_clustered = summarize_fill_queue_toxicity(flat, path_fills=path_fills)

    assert abs(res_clustered["overall"]["markout_5s_ticks"] - 0.0) < 1e-12
    assert res_clustered["overall"]["markout_5s_ci95"] > 4.0 * res_iid["overall"]["markout_5s_ci95"]
    # Exact check: sample std of +/-1 over 40 paths = sqrt(40/39), SE = sqrt(40/39)/sqrt(40) = 1/sqrt(39)
    expected_ci = 1.96 / (39.0**0.5)
    assert abs(res_clustered["overall"]["markout_5s_ci95"] - expected_ci) < 1e-9


def test_exp5_and_exp6_smoke_and_conservation(tmp_path: Path) -> None:
    """Exp 5 (calibrated BTC-PERP Hawkes) and Exp 6 (queue-position paradox) preserve < 1e-12 conservation."""
    cal_path = Path("data/deribit_btc_perp_calibration.json")
    assert cal_path.exists(), "Expected calibrated Deribit BTC-PERP JSON in data/"

    exp5 = run_exp5_real_btc_hawkes(
        calibration_path=cal_path,
        n_paths=3,
        master_seed=1001,
        output_dir=tmp_path,
        use_multiprocessing=False,
    )
    assert (tmp_path / "exp5.json").exists()
    assert len(exp5["policies_calibrated_hawkes"]) == 5
    for p_summary in exp5["policies_calibrated_hawkes"].values():
        assert p_summary["max_conservation_error"] < 1e-12
    for p_summary in exp5["policies_rate_matched_poisson"].values():
        assert p_summary["max_conservation_error"] < 1e-12

    exp6 = run_exp6_queue_toxicity_paradox(
        n_paths=5,
        master_seed=1002,
        output_dir=tmp_path,
        use_multiprocessing=False,
    )
    assert (tmp_path / "exp6.json").exists()
    assert set(exp6["policies"].keys()) == {"naive-fixed", "as-textbook", "queue-aware-full"}
    for pdata in exp6["policies"].values():
        assert pdata["path_summary"]["max_conservation_error"] < 1e-12
        qt = pdata["queue_toxicity"]
        assert qt["overall"]["n_fills"] > 0
        assert len(qt["by_initial_q_ahead"]) == 4
        assert len(qt["by_quote_age"]) == 4
        assert len(qt["by_queue_x_regime"]) == 4


def test_exp6_single_active_path_bucket_ci_non_degenerate() -> None:
    """When >=2 distinct fills land in only 1 active path out of many, CI must fall back instead of returning 0."""
    from queue_mm.accounting import FillDiagnostic
    from queue_mm.experiments import summarize_fill_queue_toxicity

    def _mk(mo5: float) -> FillDiagnostic:
        return FillDiagnostic(
            time=1.0,
            side=1,
            qty=1,
            is_maker=True,
            is_toxic_sweep=False,
            in_hawkes_burst=False,
            q_ahead_at_place=0,
            level_depth_at_place=1,
            initial_queue_quantile=0.0,
            q_ahead_before_trade=0,
            q_behind_at_fill=0,
            quote_age_s=0.1,
            obi_before_trade=0.0,
            gross_spread_ticks=0.5,
            markout_1s_ticks=mo5,
            markout_5s_ticks=mo5,
            markout_30s_ticks=mo5,
            net_edge_5s_ticks=0.5 + mo5,
        )

    f_a, f_b = _mk(2.0), _mk(4.0)
    path_fills: list[list[FillDiagnostic]] = [[f_a, f_b]] + [[] for _ in range(399)]
    res = summarize_fill_queue_toxicity([f_a, f_b], path_fills=path_fills)
    assert abs(res["overall"]["markout_5s_ticks"] - 3.0) < 1e-12
    assert res["overall"]["markout_5s_ci95"] > 0.0


def test_summarize_paths_handles_high_notional_ulp_conservation() -> None:
    """summarize_paths must accept ULP-scaled conservation errors on high-notional non-dyadic prices."""
    from queue_mm.experiments import run_monte_carlo, summarize_paths
    from queue_mm.simulator import SimConfig

    cfg = SimConfig(horizon_s=40.0, initial_mid_tick=10_000_000, tick_size=0.01)
    attrs = run_monte_carlo("naive-fixed", cfg, derive_path_seeds(42, 5))
    summary = summarize_paths(attrs)
    assert summary["n_paths"] == 5
    assert summary["max_conservation_error"] < 1e-9

