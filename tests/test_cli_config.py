"""Config loading and the run.py entry point."""

import pytest

import run
from core.config import DEFAULTS, ROOT, load_config


def test_partial_config_falls_back_to_defaults(tmp_path):
    path = tmp_path / "config.toml"
    path.write_text('[backtest]\ntop_n = 5\n[paths]\nraw = "prices"\n')
    cfg = load_config(path)

    assert cfg.backtest.top_n == 5
    assert cfg.backtest.cost_bps == DEFAULTS["backtest"]["cost_bps"]
    assert cfg.paths.raw == (tmp_path / "prices").resolve()   # relative to the config file
    assert cfg.recommend.profile == "balanced"


def test_typo_in_config_is_an_error(tmp_path):
    path = tmp_path / "config.toml"
    path.write_text("[backtest]\ntopn = 5\n")
    with pytest.raises(ValueError, match="unknown keys"):
        load_config(path)


def test_repo_config_loads():
    cfg = load_config(ROOT / "config.toml")
    assert cfg.paths.universe.exists()


def test_every_pipeline_step_points_at_an_existing_script():
    for name, args in run.steps_for("all"):
        assert (ROOT / args[0]).exists(), f"{name}: {args[0]} missing"


def test_steps_and_profile_selection(capsys):
    assert [n for n, _ in run.steps_for("all", download=False)][0] == "Clean prices"
    assert run.main(["predict", "--profile", "Conservative", "--dry-run"]) == 0
    assert "--profile conservative" in capsys.readouterr().out
