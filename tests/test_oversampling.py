"""Oversampling changes source exposure, not the source cohort or loss."""
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from dp_shift import ablation
from dp_shift.cli import parser
from dp_shift.config import load_config, parse_config
from dp_shift.evaluation import tables


def test_oversampling_loader():
    import torch
    from dp_shift.training.loaders import generator, source_loader

    n = 20000
    data = {"X": np.arange(n, dtype=np.float32).reshape(-1, 1),
            "y": np.r_[np.ones(200), np.zeros(n - 200)]}
    weights = (.91 / .99, .09 / .01)
    def loader(seed):
        return source_loader(data, 256, generator(seed), sampling_weights=weights)
    def draw(stream):
        batches = list(stream)
        return torch.cat([x for x, _ in batches]), torch.cat([y for _, y in batches])
    stream = loader(42)
    x, y = draw(stream)
    x2, y2 = draw(loader(42))
    assert len(stream) == 79 and len(x) == n and len(stream.dataset) == n
    assert y.mean().item() == pytest.approx(.09, abs=.007)
    assert torch.equal(x, x2) and torch.equal(y, y2)
    assert torch.unique(x[y == 1]).numel() <= 200
    assert not torch.equal(x, draw(stream)[0])
    for invalid in [(0, 1), (1, float('nan')), (1,)]:
        with pytest.raises(ValueError, match="Sampling weights"):
            source_loader(data, 256, generator(42), sampling_weights=invalid)


def test_oversampling_cli():
    args = parser().parse_args(['ablation', '--input', 'main', '--oversampling-from', 'prior', '--output', 'combined'])
    assert args.oversampling_from == 'prior' and args.output == 'combined'


def test_oversampling_pretraining_steps(choices):
    pytest.importorskip('opacus')
    from dp_shift.config import SelectedHyperparameters, TrainingSettings
    from dp_shift.training.loaders import generator
    from dp_shift.training.model import build_model, configure_cpu
    from dp_shift.training.train import pretrain_source
    configure_cpu()
    config = replace(parse_config(choices), source_epochs=2)
    settings = TrainingSettings(config, SelectedHyperparameters(.01))
    data = {'X': np.zeros((300, 3), dtype=np.float32), 'y': np.r_[np.ones(3), np.zeros(297)]}
    model, info = pretrain_source(build_model(3, 42), data, settings, generator(42), sampling_weights=(.91/.99, 9.))
    assert info['steps'] == 4
    with pytest.raises(ValueError, match='either'):
        pretrain_source(model, data, settings, generator(42), class_weights=(1., 9.), sampling_weights=(1., 9.))


def test_oversampling_end_to_end(experiment_inputs):
    pytest.importorskip('opacus')
    from dp_shift import sweep
    from dp_shift.data.utils import read_json, write_json
    main, config_path, records = experiment_inputs
    choices = read_json(config_path)
    choices['shift_pp'] = [-8, 2]
    write_json(config_path, choices)
    sweep.run(main, config_path, records, progress=lambda _: None)
    prior = main.with_name('prior')
    ablation.run(main, prior, config_path, records, workers=1, progress=lambda _: None)
    prior_csv = prior / 'ablation_results.csv'
    original = prior_csv.read_bytes()
    original_main = (main / 'results.csv').read_bytes()
    output = main.with_name('combined')
    result = ablation.run(main, output, config_path, records, workers=2,
                          oversampling_from=prior, progress=lambda _: None)
    assert result['new_target_runs'] == 4 and result['reused_target_runs'] == 12
    frame = pd.read_csv(output / 'ablation_results.csv')
    prior_frame = pd.read_csv(prior_csv)
    pd.testing.assert_frame_equal(
        frame.loc[frame.condition.ne('oversampled'), prior_frame.columns].reset_index(drop=True), prior_frame
    )
    low = frame.loc[frame.condition.eq('low_prevalence')].set_index(['repeat', 'method'])
    oversampled = frame.loc[frame.condition.eq('oversampled')].set_index(['repeat', 'method'])
    for col in [*tables.SOURCE, *tables.TARGET]:
        pd.testing.assert_series_equal(low[col], oversampled[col])
    assert oversampled.positive_weight.eq(1.).all()
    assert oversampled.positive_sampling_weight.gt(1.).all()
    assert oversampled.loc[oversampled.index.get_level_values('method') == 'DP-SGD', 'epsilon_achieved'].le(5).all()
    paired = pd.read_csv(output / 'paired_auprc.csv')
    contrast = paired.loc[paired.comparison.eq('oversampled_minus_reweighted')].set_index('method')
    weighted = prior_frame.loc[prior_frame.condition.eq('reweighted')].set_index(['repeat', 'method'])
    expected = (oversampled.auprc - weighted.auprc).groupby('method').mean()
    np.testing.assert_allclose(contrast.loc[expected.index, 'mean'], expected)
    assert (output / 'ablation_auprc.png').stat().st_size > 0
    assert prior_csv.read_bytes() == original
    assert (main / 'results.csv').read_bytes() == original_main

    config = load_config(config_path)
    controls, _, _ = ablation.controls_and_settings(main, config)
    legacy_columns = ['condition', *tables.LEGACY_COLUMNS, *ablation.WEIGHT_COLUMNS]
    prior_frame[legacy_columns].to_csv(prior_csv, index=False)
    recovered = ablation.read_previous(prior, controls, config)
    assert recovered[tables.REGULARIZATION].eq(0.).all().all()

    prior_frame.assign(target_weight_decay=1e-15).to_csv(prior_csv, index=False)
    with pytest.raises(ValueError, match='regularization settings'):
        ablation.read_previous(prior, controls, config)

    altered = prior_frame.copy()
    altered.loc[altered.condition.eq('reweighted'), 'target_weight_decay'] = 1e-15
    altered.to_csv(prior_csv, index=False)
    with pytest.raises(ValueError, match='reweighted regularization settings'):
        ablation.read_previous(prior, controls, config)

    prior_frame.loc[prior_frame.condition.eq('baseline'), 'auprc'] = 0.
    prior_frame.to_csv(prior_csv, index=False)
    with pytest.raises(ValueError, match='controls differ'):
        ablation.read_previous(prior, controls, config)
