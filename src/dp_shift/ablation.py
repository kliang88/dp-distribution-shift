"""Reweight only the -8 pp source cohort; reuse completed main-study controls."""

from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import partial
from multiprocessing import get_context
import os
from pathlib import Path

import numpy as np
import pandas as pd

from .config import DEFAULT_ABLATION_WORKERS, PROTOCOL, SelectedHyperparameters, TrainingSettings, load_config
from .data.prepare import DEFAULT_RECORDS, prepare_splits
from .data.sampling import plan_swaps, shifted_indices
from .data.utils import atomic_output, file_hash, require
from .evaluation import tables
from .evaluation.summarize import interval


CONDITIONS = ("baseline", "low_prevalence", "reweighted")
METHODS = ("SGD", "DP-SGD")
LEVEL = -8
EPSILON = 5.0
_worker_repeat = None


def controls_and_settings(input_path, config):
    results = tables.read(tables.results_path(input_path))
    tables.validate(results, config)
    require(LEVEL in config.shift_pp and EPSILON in config.epsilons,
            "Ablation requires main-study -8 pp and epsilon=5 runs")
    require(config.repeats >= 2, "Ablation requires at least two repeats for confidence intervals")
    controls = results.loc[(results.shift_type.eq("baseline") |
                            (results.shift_type.eq("readmission") & results.shift_pp.eq(LEVEL))) &
                           (results.method.eq("SGD") | results.epsilon.eq(EPSILON))].copy()
    controls["condition"] = np.where(controls.shift_type.eq("baseline"), CONDITIONS[0], CONDITIONS[1])
    dp = controls.loc[controls.method.eq("DP-SGD")]
    for col in ("source_lr", "source_epochs", "target_lr", "target_epochs", "seed"):
        require(controls[col].nunique() == 1, f"Inconsistent saved {col}")
    for col in ("noise_multiplier", "clipping_norm", "delta"):
        require(dp[col].nunique() == 1, f"Inconsistent saved {col}")
    first = controls.iloc[0]
    require(first.seed == config.seed and first.source_epochs == config.source_epochs and
            first.source_lr in config.source_learning_rates and first.target_lr in config.target_learning_rates and
            first.target_epochs in config.target_epoch_candidates and
            dp.clipping_norm.eq(config.clipping_norm).all() and dp.delta.eq(PROTOCOL.delta).all() and
            controls.target_steps.eq(first.target_epochs * PROTOCOL.steps_per_epoch).all(),
            "Saved training settings do not match the supplied config")
    selected = SelectedHyperparameters(float(first.source_lr), float(first.target_lr), int(first.target_epochs))
    ordinary = TrainingSettings(config, selected)
    private = TrainingSettings(config, selected, EPSILON, float(dp.noise_multiplier.iloc[0]))
    return controls, ordinary, private


def check_cohorts(controls, plans, arrays, masks, config):
    """Check reconstructed counts and return the shifted indices for each repeat."""
    cohorts = []
    for repeat, (baseline, swaps) in enumerate(plans, 1):
        low = shifted_indices(baseline, swaps["readmission", -1], abs(LEVEL) * config.pretrain_size // 100)
        for condition, indices in zip(CONDITIONS[:2], (baseline, low), strict=True):
            rows = controls.loc[controls.repeat.eq(repeat) & controls.condition.eq(condition)]
            expected = {"source_size": len(indices), "target_train_size": len(arrays["target_train"]["y"]),
                        "target_test_size": len(arrays["target_test"]["y"]),
                        "target_test_readmission_count": int(arrays["target_test"]["y"].sum()),
                        **{f"source_{kind}_count": int(mask[indices].sum()) for kind, mask in masks.items()}}
            require(len(rows) == 2 and all(rows[col].eq(value).all() for col, value in expected.items()),
                    f"Repeat {repeat}, {condition}: reconstructed cohort counts differ from saved results")
        cohorts.append(low)
    return cohorts


def paired_summary(frame):
    rows = []
    for method in METHODS:
        paired = frame.loc[frame.method.eq(method)].pivot(index="repeat", columns="condition", values="auprc")
        require(set(paired.columns) == set(CONDITIONS) and not paired.isna().any().any(), "Incomplete ablation pairs")
        for name, values in (("low_minus_baseline", paired.low_prevalence - paired.baseline),
                             ("reweighted_minus_low", paired.reweighted - paired.low_prevalence),
                             ("reweighted_minus_baseline", paired.reweighted - paired.baseline)):
            mean, half = interval(values)
            rows.append(dict(method=method, comparison=name, n=len(values), mean=mean,
                             ci_low=mean-half, ci_high=mean+half))
    return pd.DataFrame(rows)


def plot_auprc(frame, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.4, 4.2), layout="constrained")
    x = np.arange(len(CONDITIONS))
    for method, offset, color in zip(METHODS, (-.08, .08), ("#555555", "#2878B5"), strict=True):
        means, halves = zip(*(interval(frame.loc[frame.method.eq(method) & frame.condition.eq(c), "auprc"])
                              for c in CONDITIONS))
        ax.errorbar(x + offset, means, yerr=halves, fmt="o-", color=color, capsize=4,
                    label=method if method == "SGD" else "DP-SGD (ε = 5)")
    prevalence = frame.assign(prevalence=100 * frame.source_readmission_count / frame.source_size)
    p0 = prevalence.loc[prevalence.condition.eq(CONDITIONS[0]), "prevalence"].mean()
    p1 = prevalence.loc[prevalence.condition.eq(CONDITIONS[1]), "prevalence"].mean()
    ax.set_xticks(x, [f"Baseline\n({p0:.1f}%)", f"Low prevalence\n({p1:.1f}%)", f"Reweighted\n({p1:.1f}%)"])
    ax.set_ylabel("Target AUPRC")
    ax.set_title("Effect of source class reweighting on target AUPRC")
    ax.grid(axis="y", alpha=.2)
    ax.legend(frameon=False)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def train_repeat(repeat, plan, low, *, source, target, test, masks, ordinary, private):
    from .training.run import run_repeat
    from .training.train import prevalence_weights

    baseline, _ = plan
    weights = prevalence_weights(source["y"][baseline].mean(dtype=np.float64),
                                 source["y"][low].mean(dtype=np.float64))
    rows = run_repeat(repeat, plan, source, target, test, masks, ordinary, (private,),
                      source_condition=("readmission", LEVEL, low, weights))
    negative, positive = weights
    return [{**row, "condition": CONDITIONS[2], "negative_weight": negative, "positive_weight": positive}
            for row in rows]


def initialize_worker(repeat_fn):
    from .training.model import configure_cpu

    global _worker_repeat
    configure_cpu()
    _worker_repeat = repeat_fn


def worker_repeat(repeat, plan, low):
    return _worker_repeat(repeat, plan, low)


def train_repeats(repeat_fn, plans, cohorts, workers, progress):
    pending = [(repeat, plan, low) for repeat, (plan, low) in enumerate(zip(plans, cohorts, strict=True), 1)]
    rows = []
    workers = min(workers, len(pending))
    progress(f"Running {len(pending)} reweighted repeats with {workers} CPU worker(s)…")
    if workers == 1:
        from .training.model import configure_cpu

        configure_cpu()
        for repeat, plan, low in pending:
            rows.extend(repeat_fn(repeat, plan, low))
            progress(f"Completed reweighted repeat {repeat}/{len(pending)}")
        return rows

    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[name] = "1"
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn"),
                             initializer=initialize_worker, initargs=(repeat_fn,)) as executor:
        futures = {executor.submit(worker_repeat, *job): job[0] for job in pending}
        try:
            for future in as_completed(futures):
                rows.extend(future.result())
                progress(f"Completed reweighted repeat {futures[future]}/{len(pending)}")
        finally:
            for future in futures:
                future.cancel()
    return rows


def run(input_path, output, config_path, records=None, *, workers=DEFAULT_ABLATION_WORKERS, progress=print):
    require(type(workers) is int and workers > 0, "workers must be a positive integer")
    output = Path(output).resolve()
    require(not output.exists() or (output.is_dir() and not any(output.iterdir())),
            "Choose a new or empty ablation output directory")
    config = load_config(config_path)
    controls, ordinary, private = controls_and_settings(input_path, config)
    records = DEFAULT_RECORDS if records is None else records
    progress("Reconstructing main-study cohorts (no hyperparameter tuning)…")
    arrays, masks = prepare_splits(records, file_hash(records), config)
    source, target, test = (arrays[name] for name in ("source_pool", "target_train", "target_test"))
    plans = plan_swaps(source["y"], masks, config)
    cohorts = check_cohorts(controls, plans, arrays, masks, config)
    controls = controls.assign(negative_weight=1., positive_weight=1.)
    repeat_fn = partial(train_repeat, source=source, target=target, test=test, masks=masks,
                        ordinary=ordinary, private=private)
    new = train_repeats(repeat_fn, plans, cohorts, workers, progress)
    frame = pd.concat([controls, pd.DataFrame(new)], ignore_index=True)
    expected = {(r, c, m) for r in range(1, config.repeats + 1) for c in CONDITIONS for m in METHODS}
    actual = set(frame[["repeat", "condition", "method"]].itertuples(index=False, name=None))
    require(len(frame) == len(expected) and actual == expected, "Incomplete or duplicate ablation rows")
    require(frame[tables.METRICS].apply(lambda col: col.between(0, 1)).all().all(), "Invalid ablation scores")
    frame = frame[["condition", *tables.COLUMNS, "negative_weight", "positive_weight"]]
    frame = frame.sort_values(["repeat", "condition", "method"])
    summary = paired_summary(frame)
    output.mkdir(parents=True, exist_ok=True)
    for name, data in (("ablation_results.csv", frame), ("paired_auprc.csv", summary)):
        with atomic_output(output / name) as temporary:
            data.to_csv(temporary, index=False)
    with atomic_output(output / "ablation_auprc.png") as temporary:
        plot_auprc(frame, temporary)
    return {"new_pretraining_runs": config.repeats, "new_target_runs": len(new),
            "reused_target_runs": len(controls), "output": str(output)}
