"""Source-only learning curves for the four prevalence ablation conditions."""

from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from .ablation import ALL_CONDITIONS, check_cohorts, controls_and_settings, train_repeats
from .config import DEFAULT_ABLATION_WORKERS, load_config
from .data.prepare import DEFAULT_RECORDS, prepare_splits
from .data.sampling import plan_swaps
from .data.utils import atomic_output, file_hash, require, write_json
from .evaluation import tables
from .evaluation.summarize import interval


CHECKPOINTS = (1, 8, 16, 32)
CURVE_METADATA = "learning_curves_metadata.json"
LABELS = ("Baseline", "Low prevalence", "Reweighting", "Oversampling")


def checkpoint_epochs(epochs):
    return tuple(sorted({e for e in CHECKPOINTS if e <= epochs} | {epochs}))


def diagnose_repeat(repeat, plan, low, *, source, validation, ordinary):
    from .training.loaders import generator
    from .training.model import build_model
    from .training.train import pretrain_source, prevalence_weights
    from .training.tune import predict

    baseline, _ = plan
    config = ordinary.config
    seed = config.seed_for("initialization") + repeat - 1
    shuffle_seed = config.seed_for("source_shuffle") + repeat - 1
    weights = prevalence_weights(source["y"][baseline].mean(dtype=np.float64),
                                 source["y"][low].mean(dtype=np.float64))
    checkpoints = checkpoint_epochs(config.source_epochs)
    rows = []
    for condition in ALL_CONDITIONS:
        indices = baseline if condition == "baseline" else low
        cohort = {key: values[indices] for key, values in source.items()}

        def log_epoch(epoch, model):
            if epoch not in checkpoints:
                return
            # Score unique training patients, not the oversampled stream or weighted loss.
            train_auc = float(roc_auc_score(cohort["y"], predict(model, cohort)))
            val_auc = float(roc_auc_score(validation["y"], predict(model, validation)))
            rows.append(dict(repeat=repeat, condition=condition, epoch=epoch,
                             train_auroc=train_auc, validation_auroc=val_auc,
                             generalization_gap=train_auc - val_auc))

        pretrain_source(build_model(source["X"].shape[1], seed), cohort, ordinary,
                        generator(shuffle_seed),
                        class_weights=weights if condition == "reweighted" else None,
                        sampling_weights=weights if condition == "oversampled" else None,
                        on_epoch_end=log_epoch)
    return rows


def plot_curves(frame, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.8), sharey=True, layout="constrained")
    colors = ("#238443", "#555555", "#D97706", "#2878B5")
    for ax, metric, title in zip(axes, ("train_auroc", "validation_auroc"),
                                 ("Source training", "Public proxy validation"), strict=True):
        for condition, label, color in zip(ALL_CONDITIONS, LABELS, colors, strict=True):
            group = frame.loc[frame.condition.eq(condition)].groupby("epoch")[metric]
            epochs, means, halves = zip(*((epoch, *interval(values)) for epoch, values in group))
            ax.errorbar(epochs, means, yerr=halves, fmt="o-", color=color, capsize=3, label=label)
        ax.set_title(title)
        ax.set_xlabel("Pretraining epoch")
        ax.set_xticks(sorted(frame.epoch.unique()))
        ax.grid(alpha=.2)
    axes[0].set_ylabel("AUROC")
    axes[1].legend(frameon=False, fontsize=8)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def run(input_path, output, config_path, records=None, *, repeats=5,
        workers=DEFAULT_ABLATION_WORKERS, progress=print):
    config = load_config(config_path)
    require(type(repeats) is int and 2 <= repeats <= config.repeats,
            "Choose between 2 and the configured number of repeats")
    require(type(workers) is int and workers > 0, "workers must be a positive integer")
    output = Path(output).resolve()
    require(not output.exists() or (output.is_dir() and not any(output.iterdir())),
            "Choose a new or empty overfitting output directory")
    main_path = tables.results_path(input_path)
    main_hash = file_hash(main_path)
    controls, ordinary, _ = controls_and_settings(main_path, config)
    require(file_hash(main_path) == main_hash, "Main results changed while reading them")
    records = DEFAULT_RECORDS if records is None else records
    progress("Reconstructing original source cohorts and public proxy validation split…")
    arrays, masks = prepare_splits(records, file_hash(records), config)
    source = arrays["source_pool"]
    plans = plan_swaps(source["y"], masks, config)
    cohorts = check_cohorts(controls, plans, arrays, masks, config)
    repeat_fn = partial(diagnose_repeat, source=source, validation=arrays["proxy_validation"], ordinary=ordinary)
    rows = train_repeats(repeat_fn, plans[:repeats], cohorts[:repeats], workers, progress, label="source diagnostic")
    frame = pd.DataFrame(rows).sort_values(["repeat", "condition", "epoch"])
    expected = {(r, c, e) for r in range(1, repeats + 1) for c in ALL_CONDITIONS
                for e in checkpoint_epochs(config.source_epochs)}
    require(len(frame) == len(expected) and set(frame[["repeat", "condition", "epoch"]].itertuples(index=False, name=None)) == expected,
            "Incomplete or duplicate learning curve rows")
    require(frame[["train_auroc", "validation_auroc"]].apply(lambda col: col.between(0, 1)).all().all(),
            "Invalid learning curve AUROC")
    output.mkdir(parents=True, exist_ok=True)
    with atomic_output(output / "learning_curves.csv") as temporary:
        frame.to_csv(temporary, index=False)
    with atomic_output(output / CURVE_METADATA) as temporary:
        write_json(temporary, {"main_results_sha256": main_hash})
    with atomic_output(output / "learning_curves.png") as temporary:
        plot_curves(frame, temporary)
    return {"source_pretraining_runs": repeats * len(ALL_CONDITIONS), "target_training_runs": 0,
            "rows": len(frame), "output": str(output)}
