"""Test absolute-score paper figures without running model training."""

import pandas as pd
import pytest

from dp_shift.ablation import ALL_CONDITIONS
from dp_shift.cli import main as cli_main
from dp_shift.data.utils import file_hash, write_json
from dp_shift.evaluation import paper
from dp_shift.overfitting import CURVE_METADATA


@pytest.fixture
def saved_inputs(tmp_path, signed_results):
    main = signed_results(repeats=3, levels=(-8, 8), epsilons=(1., 5., 10.))
    baseline = main.loc[main.shift_type.eq("baseline") &
                        (main.method.eq("SGD") | main.epsilon.eq(5))].assign(condition="baseline")
    low = main.loc[main.shift_type.eq("readmission") & main.shift_pp.eq(-8) &
                   (main.method.eq("SGD") | main.epsilon.eq(5))].assign(condition="low_prevalence")
    ablation = pd.concat([baseline, low, low.assign(condition="reweighted", auprc=.15),
                          low.assign(condition="oversampled", auprc=.14)], ignore_index=True)
    curves = pd.DataFrame([dict(repeat=r, condition=c, epoch=e, train_auroc=.6, validation_auroc=.55)
                           for r in (1, 2) for c in ALL_CONDITIONS for e in (1, 3)])
    paths = [tmp_path / name for name in ("results.csv", "ablation_results.csv", "learning_curves.csv")]
    for frame, path in zip((main, ablation, curves), paths):
        frame.to_csv(path, index=False)
    return paths


def test_paper_figures_cli(saved_inputs, tmp_path):
    main, ablation, curves = saved_inputs
    output = tmp_path / "figures"
    cli_main(["paper-figures", "--input", str(main), "--ablation", str(ablation),
              "--overfitting", str(curves), "--output", str(output)])
    assert {p.name for p in output.iterdir()} == {
        f"figure_{name}.png" for name in ("1_pretraining", "2_source_shift",
                                          "3_class_balancing", "4_learning_curves",
                                          "5_pretraining_auroc")}
    assert all(p.stat().st_size > 0 for p in output.iterdir())


def test_shifted_scores_average_within_repeat(saved_inputs):
    main, _, _ = paper.read_inputs(*saved_inputs)
    groups = paper.pretraining_groups(main, "shifted")
    assert len(groups) == 3 * 4  # three repeats, three privacy budgets plus SGD
    assert groups.auprc.tolist() == pytest.approx([.2] * len(groups))
    assert groups.loc[groups.method.eq("SGD"), "epsilon"].isna().all()


def test_rejects_mismatched_ablation_controls(saved_inputs):
    path = saved_inputs[1]
    frame = pd.read_csv(path)
    frame.loc[frame.condition.eq("baseline"), "auprc"] += .01
    frame.to_csv(path, index=False)
    with pytest.raises(ValueError, match="Ablation controls differ"):
        paper.read_inputs(*saved_inputs)


def test_rejects_incomplete_learning_curves(saved_inputs):
    path = saved_inputs[2]
    pd.read_csv(path).iloc[:-1].to_csv(path, index=False)
    with pytest.raises(ValueError, match="learning curve grid"):
        paper.read_inputs(*saved_inputs)


def test_learning_curve_provenance(saved_inputs):
    main, _, curves = saved_inputs
    messages = []
    paper.read_inputs(*saved_inputs, progress=messages.append)
    assert messages == ["Learning curve provenance could not be verified because metadata is missing"]

    metadata = curves.with_name(CURVE_METADATA)
    write_json(metadata, {"main_results_sha256": file_hash(main)})
    messages.clear()
    paper.read_inputs(*saved_inputs, progress=messages.append)
    assert not messages

    write_json(metadata, {"main_results_sha256": file_hash(curves)})
    with pytest.raises(ValueError, match="different main results"):
        paper.read_inputs(*saved_inputs, progress=messages.append)


def test_rejects_missing_checkpoint_across_all_conditions(saved_inputs):
    path = saved_inputs[2]
    frame = pd.read_csv(path)
    frame.loc[frame.epoch.ne(1)].to_csv(path, index=False)
    with pytest.raises(ValueError, match="learning curve grid"):
        paper.read_inputs(*saved_inputs)
