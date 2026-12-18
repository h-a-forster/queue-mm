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

