"""The grid of the hyperparameter study: scripts/run_hyperparameters.py."""
import importlib.util
import inspect
from pathlib import Path

import pytest

import classical

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "run_hyperparameters.py"
spec = importlib.util.spec_from_file_location("run_hyperparameters_script", SCRIPT)
study = importlib.util.module_from_spec(spec)
spec.loader.exec_module(study)

VARIANTS = [(model, tag) for model, variants in study.GRID.items() for tag in variants]


def factory_defaults(model: str) -> dict:
    if model == "cnn":
        cnn = pytest.importorskip("cnn")
        factory = cnn.CnnModel
    else:
        factory = classical.MODELS[model]
    return {name: parameter.default for name, parameter in inspect.signature(factory).parameters.items()}


@pytest.mark.parametrize("model, tag", VARIANTS)
def test_a_variant_changes_one_setting_of_the_reference_configuration(model, tag):
    setting = study.GRID[model][tag]
    assert len(setting) == 1
    (key, value), = setting.items()
    defaults = factory_defaults(model)
    assert key in defaults, f"{key} is not a setting of {model}"
    reference = defaults[key]
    assert (tuple(value) if isinstance(value, list) else value) != reference


def test_no_two_variants_share_a_name_or_a_setting():
    names = [f"{model}-{tag}" for model, tag in VARIANTS]
    assert len(set(names)) == len(names)
    for variants in study.GRID.values():
        settings = [repr(sorted(setting.items())) for setting in variants.values()]
        assert len(set(settings)) == len(settings)


@pytest.mark.parametrize("model, tag", VARIANTS)
def test_the_command_runs_the_shared_cross_validation_and_keeps_away_from_the_test_sets(model, tag, tmp_path):
    command = study.variant_command(model, tag, study.GRID[model][tag], tmp_path, jobs=2)
    script = Path(command[1]).name
    assert script == ("train_cnn.py" if model == "cnn" else "train_classical.py")
    assert command[command.index("--protocol") + 1] == "cv"
    assert command[command.index("--tag") + 1] == tag  # a tagged run cannot replace a reference result
    assert command[command.index("--out") + 1] == str(tmp_path)
    assert "--overwrite" not in command and not any("evaluate_test" in part for part in command)
    if model != "cnn":
        assert command[command.index("--models") + 1] == model
    assert "--data" not in command
    elsewhere = study.variant_command(model, tag, study.GRID[model][tag], tmp_path, jobs=2, data="/somewhere")
    assert elsewhere[elsewhere.index("--data") + 1] == "/somewhere"


def test_the_cnn_command_spells_a_list_as_separate_numbers(tmp_path):
    command = study.variant_command("cnn", "half", {"widths": [16, 32, 64, 64]}, tmp_path, jobs=None)
    at = command.index("--widths")
    assert command[at + 1:at + 5] == ["16", "32", "64", "64"]
