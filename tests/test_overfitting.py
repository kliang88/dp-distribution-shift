"""Source-only diagnostic: checkpoint logging must not alter model training."""
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
import torch

from dp_shift import overfitting
from dp_shift.ablation import ALL_CONDITIONS
from dp_shift.cli import parser
from dp_shift.config import SelectedHyperparameters, TrainingSettings, parse_config
from dp_shift.data.prepare import prepare_splits
from dp_shift.data.sampling import plan_swaps, shifted_indices
from dp_shift.data.utils import file_hash, read_json, write_json
from dp_shift.training.loaders import generator
from dp_shift.training.model import build_model, configure_cpu
from dp_shift.training.train import pretrain_source
from dp_shift.training.tune import predict


def test_diagnostic_cli():
    args = parser().parse_args(["overfitting", "--input", "results/final"])
    assert args.repeats == 5 and args.output == "results/overfitting"
    assert overfitting.checkpoint_epochs(32) == (1, 8, 16, 32)
    assert overfitting.checkpoint_epochs(3) == (1, 3)


@pytest.mark.parametrize("kwargs", [{}, {"class_weights": (.9, 3.)}, {"sampling_weights": (.9, 3.)}])
def test_logging_does_not_change_training(choices, kwargs):
    configure_cpu()
    config = replace(parse_config(choices), source_epochs=3)
    settings = TrainingSettings(config, SelectedHyperparameters(.01))
    rng = np.random.default_rng(42)
    data = {"X": rng.normal(size=(300, 4)).astype(np.float32),
            "y": (np.arange(300) % 5 == 0).astype(np.float32)}
    reference, ref_info = pretrain_source(build_model(4, 42), data, settings, generator(7), **kwargs)
    seen = []

    def log(epoch, model):
        assert model.training
        seen.append(epoch)
        predict(model, data)

    observed, info = pretrain_source(build_model(4, 42), data, settings, generator(7),
                                    on_epoch_end=log, **kwargs)
    assert seen == [1, 2, 3] and observed.training
    assert info == ref_info == {"steps": 6}
    for a, b in zip(reference.parameters(), observed.parameters()):
        torch.testing.assert_close(a, b, rtol=0, atol=0)


@pytest.mark.parametrize("workers", [1, 2])
def test_diagnostic_end_to_end(experiment_inputs, signed_results, workers):
    output, config_path, records = experiment_inputs
    choices = read_json(config_path)
    choices["shift_pp"] = [-8, 2]
    choices["pretraining"]["epochs"] = 3
    write_json(config_path, choices)
    config = parse_config(choices)
    arrays, masks = prepare_splits(records, file_hash(records), config)
    plans = plan_swaps(arrays["source_pool"]["y"], masks, config)
    frame = signed_results(repeats=2, levels=(-8, 2), epsilons=(5.,))
    frame["target_train_size"] = 24
    frame["target_test_size"] = 80
    frame["target_test_readmission_count"] = int(arrays["target_test"]["y"].sum())
    frame["target_epochs"] = 1
    frame["target_steps"] = 12
    frame.loc[frame.method.eq("DP-SGD"), "clipping_norm"] = .7
    for repeat, (baseline, swaps) in enumerate(plans, 1):
        for kind, level in [("baseline", 0), *[(k, l) for k in masks for l in (-8, 2)]]:
            ix = baseline if level == 0 else shifted_indices(baseline, swaps[kind, int(np.sign(level))], abs(level)*config.pretrain_size//100)
            sel = frame.repeat.eq(repeat) & frame.shift_type.eq(kind) & frame.shift_pp.eq(level)
            frame.loc[sel, "source_size"] = len(ix)
            frame.loc[sel, "source_lr"] = .01
            for name, mask in masks.items():
                frame.loc[sel, f"source_{name}_count"] = int(mask[ix].sum())
    main = output.with_name("results.csv")
    frame.to_csv(main, index=False)
    original = main.read_bytes()
    result = overfitting.run(main, output, config_path, records, repeats=2, workers=workers, progress=lambda _: None)
    assert result["source_pretraining_runs"] == 8 and result["target_training_runs"] == 0
    curves = pd.read_csv(output / "learning_curves.csv")
    assert len(curves) == 16 and set(curves.condition) == set(ALL_CONDITIONS)
    assert set(curves.epoch) == {1, 3}
    np.testing.assert_allclose(curves.generalization_gap, curves.train_auroc - curves.validation_auroc)
    assert (output / "learning_curves.png").stat().st_size > 0
    assert read_json(output / overfitting.CURVE_METADATA) == {"main_results_sha256": file_hash(main)}
    assert main.read_bytes() == original
