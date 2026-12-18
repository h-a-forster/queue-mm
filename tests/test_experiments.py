"""Tests for deterministic experiment runner and JSON summary schema."""

from __future__ import annotations

from pathlib import Path

from queue_mm.experiments import derive_path_seeds, run_all_experiments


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
