from pathlib import Path

import pytest

from nhanes_cv_risk.config import load_config


def test_load_config_reads_required_and_default_fields(tmp_path: Path) -> None:
    cfg_file = tmp_path / "exp.yaml"
    cfg_file.write_text(
        "name: demo\ndata_path: data/processed/demo.parquet\ntarget: outcome\n"
        "params:\n  max_depth: 4\n",
        encoding="utf-8",
    )

    cfg = load_config(cfg_file)

    assert cfg.name == "demo"
    assert cfg.data_path == Path("data/processed/demo.parquet")
    assert cfg.seed == 42
    assert cfg.params == {"max_depth": 4}


def test_load_config_rejects_missing_keys(tmp_path: Path) -> None:
    cfg_file = tmp_path / "bad.yaml"
    cfg_file.write_text("name: demo\n", encoding="utf-8")

    with pytest.raises(ValueError, match="data_path, target"):
        load_config(cfg_file)


def test_module_configs_in_repo_are_valid() -> None:
    for cfg_file in Path(__file__).parents[1].joinpath("configs").glob("*.yaml"):
        load_config(cfg_file)
