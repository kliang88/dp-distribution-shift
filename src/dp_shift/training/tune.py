"""Select one set of training parameters on the public proxy splits."""

import numpy as np
import torch
from sklearn.metrics import average_precision_score, brier_score_loss

from dp_shift.config import PROTOCOL, SelectedHyperparameters, TrainingSettings
from dp_shift.data.utils import require
from .loaders import generator
from .model import build_model, model_state
from .privacy import calibrate_noise
from .train import pretrain_source, train_target


def settings(config, selected, epsilon=None, *, target_weight_decay=None):
    noise = None
    if epsilon is not None:
        noise = calibrate_noise(selected.target_epochs, PROTOCOL.steps_per_epoch, PROTOCOL.delta,
                                epsilon, epsilon * (7.99 / 8))
    return TrainingSettings(config, selected, epsilon, noise, target_weight_decay)


@torch.inference_mode()
def predict(model, data):
    model.eval()
    size = PROTOCOL.prediction_batch_size
    result = np.empty(len(data["y"]), dtype=np.float32)
    for start in range(0, len(result), size):
        features = torch.as_tensor(data["X"][start:start + size], dtype=torch.float32)
        result[start:start + size] = torch.sigmoid(model(features).squeeze(-1)).numpy()
    require(np.isfinite(result).all(), "Nonfinite predictions")
    return result


def proxy_scores(model, validation):
    probability = predict(model, validation)
    labels = validation["y"]
    return float(average_precision_score(labels, probability)), float(brier_score_loss(labels, probability))


def best_candidate(candidates):
    """Select on AP, with ties broken by Brier score, epochs, then learning rate."""
    require(bool(candidates), "No valid public tuning candidates")
    best = max(row[0] for row in candidates)
    return min((row for row in candidates if row[0] >= best - 1e-6), key=lambda row: row[1:4])


def select_hyperparameters(config, source, proxy, validation):
    indices = np.random.RandomState(config.seed_for("tuning_sample")).choice(
        len(source["y"]), config.pretrain_size, replace=False)
    indices.sort()
    public_source = {name: array[indices] for name, array in source.items()}
    dimension = source["X"].shape[1]
    seed = config.seed_for("tuning_initialization")
    # Stage 1: select source LR at zero (or smallest configured decay), then decay.
    # Reuse the winning initial source candidate in the decay search.
    def source_candidate(lr, decay):
        selected = SelectedHyperparameters(lr, source_weight_decay=decay)
        model, _ = pretrain_source(build_model(dimension, seed), public_source, settings(config, selected),
                                   generator(config.seed_for("tuning_source_shuffle")))
        return (*proxy_scores(model, validation), 0, lr, decay, model_state(model))

    source_base = config.source_decays[0]
    source_winner = best_candidate(
        [source_candidate(lr, source_base) for lr in config.source_learning_rates])
    _, _, _, source_lr, _, initial = source_winner
    if len(config.source_decays) > 1:
        # Candidate field 3 is decay here, so ties prefer smaller coefficients.
        candidates = []
        for decay in config.source_decays:
            ap, brier, _, _, _, state = source_winner if decay == source_base else source_candidate(source_lr, decay)
            candidates.append((ap, brier, 0, decay, state))
        _, _, _, source_decay, initial = best_candidate(candidates)
    else:
        source_decay = source_base

    # Stage 2: preserve the shared LR/epoch protocol, then tune decay separately
    # for SGD/DP-SGD and scratch/pretrained. DP tuning uses reference_epsilon.
    regimes = (("sgd", False), ("sgd", True), ("dp_sgd", False), ("dp_sgd", True))
    cache = {}
    def target_scores(lr, epochs, decay, method, pretrained):
        key = (lr, epochs, decay, method, pretrained)
        if key not in cache:
            selected = SelectedHyperparameters(source_lr, lr, epochs, source_decay)
            epsilon = config.reference_epsilon if method == "dp_sgd" else None
            chosen = settings(config, selected, epsilon, target_weight_decay=decay)
            model = build_model(dimension, seed)
            if pretrained:
                model.load_state_dict(initial)
            sampling = generator(config.seed_for("tuning_sampling") + (method == "dp_sgd"))
            # Common public proxy random numbers across weight decay candidates.
            noise = generator(config.seed_for(f"tuning_noise:{lr}:{epochs}:{pretrained}")) if method == "dp_sgd" else None
            trained, _ = train_target(model, proxy, chosen, method, sampling, noise)
            cache[key] = proxy_scores(trained, validation)
        return cache[key]

    target_base = config.target_decays[0]
    candidates = []
    for lr in config.target_learning_rates:
        for epochs in config.target_epoch_candidates:
            scores = [target_scores(lr, epochs, target_base, *regime) for regime in regimes]
            candidates.append((*np.mean(scores, axis=0), epochs, lr))
    _, _, epochs, lr = best_candidate(candidates)
    decays = [best_candidate([(*target_scores(lr, epochs, decay, *regime), 0, decay)
                              for decay in config.target_decays])[3] for regime in regimes]
    sgd_scratch, sgd_pretrained, dp_sgd_scratch, dp_sgd_pretrained = decays
    return SelectedHyperparameters(source_lr, lr, epochs, source_weight_decay=source_decay,
                                   sgd_scratch_weight_decay=sgd_scratch,
                                   sgd_pretrained_weight_decay=sgd_pretrained,
                                   dp_sgd_scratch_weight_decay=dp_sgd_scratch,
                                   dp_sgd_pretrained_weight_decay=dp_sgd_pretrained)
