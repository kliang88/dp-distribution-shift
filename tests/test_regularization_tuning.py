"""Public weight-decay selection and reuse across the pipeline."""
from dataclasses import asdict, replace

import numpy as np
import pytest

from dp_shift.config import SelectedHyperparameters, TrainingSettings, parse_config
from dp_shift.ablation import controls_and_settings
from dp_shift.evaluation import tables


@pytest.mark.parametrize('invalid', [[], [0, 0], [-1], [True], [float('inf')], '0.01'])
def test_invalid_decay_grid(choices, invalid):
    choices['regularization'] = {'target_weight_decay_grid': invalid}
    with pytest.raises(ValueError):
        parse_config(choices)


def test_grid_and_fixed_config(choices):
    choices['regularization'] = {'source_weight_decay': .001, 'target_weight_decay_grid': [.01, 0, .001]}
    cfg = parse_config(choices)
    assert cfg.source_decays == (.001,) and cfg.target_decays == (0, .001, .01)
    choices['regularization']['target_weight_decay'] = 0
    with pytest.raises(ValueError):
        parse_config(choices)


def test_selected_settings_roundtrip_and_resolution(choices):
    cfg = parse_config(choices)
    chosen = SelectedHyperparameters(.01, .03, 8, .001, 0., .0001, .01, .001)
    restored = SelectedHyperparameters(**asdict(chosen))
    for epsilon, expected in [(None, (0., .0001)), (5., (.01, .001)), (10., (.01, .001))]:
        setting = TrainingSettings(cfg, restored, epsilon)
        assert setting.source_decay == .001
        assert tuple(setting.for_target(p).target_decay for p in (False, True)) == expected


def test_saved_regime_decays_reused_by_ablation(tmp_path, choices, signed_results):
    frame = signed_results(2, (-8, 2), (5., 10.))
    scratch = frame.shift_type.eq('scratch')
    ordinary = frame.method.eq('SGD')
    frame.loc[~scratch, 'source_weight_decay'] = .001
    frame.loc[scratch & ordinary, 'target_weight_decay'] = 0.
    frame.loc[~scratch & ordinary, 'target_weight_decay'] = .0001
    frame.loc[scratch & ~ordinary, 'target_weight_decay'] = .01
    frame.loc[~scratch & ~ordinary, 'target_weight_decay'] = .001
    cfg = replace(parse_config(choices), shift_pp=(-8, 2), epsilons=(5., 10.), pretrain_size=1000,
                  source_epochs=3, clipping_norm=1., source_learning_rates=(.03,), target_epoch_candidates=(2,),
                  source_weight_decay_grid=(0., .001), target_weight_decay_grid=(0., .0001, .001, .01))
    path = tmp_path / 'results.csv'
    frame.to_csv(path, index=False)
    _, sgd, dp = controls_and_settings(path, cfg)
    assert sgd.source_decay == .001
    assert sgd.for_target(False).target_decay == 0.
    assert sgd.for_target(True).target_decay == .0001
    assert dp.for_target(False).target_decay == .01
    assert dp.for_target(True).target_decay == .001
    inconsistent = frame.copy()
    inconsistent.loc[inconsistent.index[-1], 'target_weight_decay'] = .01
    with pytest.raises(ValueError, match='regularization settings'):
        tables.validate(inconsistent, cfg)
    with pytest.raises(ValueError, match='regularization settings'):
        tables.validate(frame, replace(cfg, target_weight_decay_grid=(0.,)))


def test_proxy_search_picks_each_regime(monkeypatch, choices):
    pytest.importorskip('opacus')
    from dp_shift.training import tune
    choices['regularization'] = {'source_weight_decay_grid': [0., .001], 'target_weight_decay_grid': [0., .001, .01]}
    cfg = parse_config(choices)
    data = {'X': np.zeros((100, 3), dtype=np.float32), 'y': np.tile([0, 1], 50)}
    class Model:
        pretrained = False
        score = 0.
        def load_state_dict(self, state):
            self.pretrained = True
    calls = []
    def pretrain(model, cohort, chosen, rng):
        assert len(cohort['y']) == cfg.pretrain_size
        model.score = .9 if chosen.source_decay == .001 else .5
        return model, {}
    def target(model, proxy, chosen, method, rng, noise):
        assert proxy is data
        wanted = {('sgd', False): 0., ('sgd', True): .001,
                  ('dp_sgd', False): .01, ('dp_sgd', True): 0.}[method, model.pretrained]
        assert chosen.source_decay == .001
        assert chosen.epsilon == (cfg.reference_epsilon if method == 'dp_sgd' else None)
        model.score = .9 if chosen.target_decay == wanted else .5
        calls.append((method, model.pretrained, chosen.target_decay))
        return model, {}
    monkeypatch.setattr(tune, 'build_model', lambda *args: Model())
    monkeypatch.setattr(tune, 'model_state', lambda model: {})
    monkeypatch.setattr(tune, 'pretrain_source', pretrain)
    monkeypatch.setattr(tune, 'train_target', target)
    monkeypatch.setattr(tune, 'proxy_scores', lambda model, validation: (model.score, .1))
    monkeypatch.setattr(tune, 'calibrate_noise', lambda *args: 1.)
    selected = tune.select_hyperparameters(cfg, data, data, data)
    assert selected == SelectedHyperparameters(.01, .01, 1, .001, 0., .001, .01, 0.)
    assert len(calls) == len(set(calls)) == 12
