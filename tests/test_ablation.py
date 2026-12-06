"""Checks for the small prevalence-reweighting ablation."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from dp_shift.ablation import CONDITIONS, controls_and_settings, paired_summary, plot_auprc, check_cohorts
from dp_shift.cli import parser
from dp_shift.config import parse_config
from dp_shift.data.sampling import plan_swaps, shifted_indices


def test_ablation_cli():
    args = parser().parse_args(["ablation", "--input", "results/main"])
    assert args.output == "results/prevalence_ablation"
    assert args.config == "configs/experiment.json"
    assert args.workers == 8
    assert parser().parse_args(["ablation", "--input", "results/main", "--workers", "2"]).workers == 2


def test_controls_and_saved_settings(tmp_path, choices, signed_results):
    frame = signed_results(repeats=2, levels=(-8, 2), epsilons=(5.,))
    path = tmp_path / "results.csv"
    frame.to_csv(path, index=False)
    config = replace(parse_config(choices), shift_pp=(-8, 2), pretrain_size=1000,
                     source_epochs=3, clipping_norm=1., source_learning_rates=(.03,), target_epoch_candidates=(2,))
    controls, ordinary, private = controls_and_settings(path, config)
    assert len(controls) == 8
    assert set(controls.condition) == set(CONDITIONS[:2])
    assert ordinary.selected.source_lr == .03 and ordinary.selected.target_epochs == 2
    assert private.epsilon == 5. and private.noise_multiplier == .4
    with pytest.raises(ValueError, match="settings"):
        controls_and_settings(path, replace(config, seed=43))


def test_reconstructed_cohort_validation(choices):
    config = replace(parse_config(choices), shift_pp=(-8,), pretrain_size=100)
    labels = np.tile([0, 0, 1, 0, 1], 200)
    masks = {"readmission": labels == 1}
    plans = plan_swaps(labels, masks, config)
    arrays = {"target_train": {"y": labels[:24]}, "target_test": {"y": labels[:80]}}
    rows = []
    for repeat, (baseline, swaps) in enumerate(plans, 1):
        low = shifted_indices(baseline, swaps["readmission", -1], 8)
        for condition, indices in zip(CONDITIONS[:2], (baseline, low)):
            for method in ("SGD", "DP-SGD"):
                rows.append(dict(repeat=repeat, condition=condition, method=method, source_size=100,
                                 source_readmission_count=int(labels[indices].sum()), target_train_size=24,
                                 target_test_size=80, target_test_readmission_count=int(labels[:80].sum())))
    controls = pd.DataFrame(rows)
    check_cohorts(controls, plans, arrays, masks, config)
    controls.loc[0, "source_readmission_count"] += 1
    with pytest.raises(ValueError, match="cohort counts"):
        check_cohorts(controls, plans, arrays, masks, config)


def test_paired_comparisons_and_figure(tmp_path):
    rows = []
    for repeat, gain in enumerate((.01, .03), 1):
        for method in ("SGD", "DP-SGD"):
            for condition, score, count in zip(CONDITIONS, (.20, .15, .15 + gain), (1800, 200, 200)):
                rows.append(dict(repeat=repeat, condition=condition, method=method, auprc=score,
                                 source_size=20000, source_readmission_count=count))
    frame = pd.DataFrame(rows)
    summary = paired_summary(frame)
    assert len(summary) == 6
    recovery = summary.loc[summary.comparison.eq("reweighted_minus_low")]
    assert recovery["mean"].to_numpy() == pytest.approx([.02, .02])
    assert recovery.ci_low.lt(recovery["mean"]).all()
    assert recovery.ci_high.gt(recovery["mean"]).all()
    plot_auprc(frame, tmp_path / "plot.png")
    assert (tmp_path / "plot.png").stat().st_size > 0


def test_weighted_source_loss():
    pytest.importorskip("opacus")
    import torch
    from torch.nn import functional as F
    from dp_shift.training.model import build_model
    from dp_shift.training.train import make_optimizer, prevalence_weights, step_batch

    neg, pos = prevalence_weights(.09, .01)
    assert pos == pytest.approx(9.)
    assert .99 * neg + .01 * pos == pytest.approx(1.)
    model, reference = build_model(3, 42), build_model(3, 42)
    x = torch.tensor([[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]])
    y = torch.tensor([0., 1., 0.])
    expected = F.binary_cross_entropy_with_logits(reference(x).squeeze(-1), y,
                                                   weight=torch.tensor([neg, pos, neg]), reduction="mean")
    expected.backward()
    make_optimizer(reference, .01).step()
    observed = step_batch(model, make_optimizer(model, .01), x, y, len(y), class_weights=(neg, pos))
    assert observed == pytest.approx(expected.item())
    for a, b in zip(model.parameters(), reference.parameters()):
        torch.testing.assert_close(a, b)
    with pytest.raises(ValueError, match="source-only"):
        step_batch(model, make_optimizer(model, .01), x, y, len(y), private=True, class_weights=(neg, pos))


@pytest.mark.parametrize("workers,tuned", [(1, False), (2, False), (1, True)])
def test_ablation_end_to_end(experiment_inputs, workers, tuned):
    pytest.importorskip("opacus")
    from dp_shift import ablation, sweep
    from dp_shift.data.utils import read_json, write_json

    main_output, config_path, records = experiment_inputs
    choices = read_json(config_path)
    choices["shift_pp"] = [-8, 2]
    choices["regularization"] = (dict(source_weight_decay_grid=[0., .0001], target_weight_decay_grid=[0., .001])
                                 if tuned else dict(source_weight_decay=.0001, target_weight_decay=.001))
    write_json(config_path, choices)
    sweep.run(main_output, config_path, records, progress=lambda _: None)
    original = (main_output / "results.csv").read_bytes()
    output = main_output.with_name("ablation")
    result = ablation.run(main_output, output, config_path, records, workers=workers, progress=lambda _: None)
    assert result["new_pretraining_runs"] == 2
    assert result["new_target_runs"] == 4
    assert result["reused_target_runs"] == 8
    frame = pd.read_csv(output / "ablation_results.csv")
    assert len(frame) == 12
    if tuned:
        assert frame.source_weight_decay.isin([0., .0001]).all()
        assert frame.target_weight_decay.isin([0., .001]).all()
    else:
        assert frame.source_weight_decay.eq(.0001).all()
        assert frame.target_weight_decay.eq(.001).all()
    low = frame.loc[frame.condition.eq("low_prevalence")].set_index(["repeat", "method"])
    weighted = frame.loc[frame.condition.eq("reweighted")].set_index(["repeat", "method"])
    for col in ("source_size", "source_readmission_count", "source_age_count", "source_circulatory_count",
                "source_complexity_count", "target_steps", "source_weight_decay", "target_weight_decay"):
        pd.testing.assert_series_equal(low[col], weighted[col])
    assert weighted.positive_weight.gt(1).all()
    assert weighted.loc[weighted.index.get_level_values("method") == "DP-SGD", "epsilon_achieved"].le(5).all()
    assert (main_output / "results.csv").read_bytes() == original
