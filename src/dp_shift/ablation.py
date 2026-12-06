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
ALL_CONDITIONS = (*CONDITIONS, "oversampled")
WEIGHT_COLUMNS = ["negative_weight", "positive_weight"]
SAMPLING_COLUMNS = ["negative_sampling_weight", "positive_sampling_weight"]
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

    def decay(method, scratch):
        rows = results.loc[results.method.eq(method) & results.shift_type.eq("scratch").eq(scratch)]
        return float(rows.target_weight_decay.iloc[0])
    selected = SelectedHyperparameters(float(first.source_lr), float(first.target_lr), int(first.target_epochs),
                                       source_weight_decay=float(first.source_weight_decay),
                                       sgd_scratch_weight_decay=decay("SGD", True),
                                       sgd_pretrained_weight_decay=decay("SGD", False),
                                       dp_sgd_scratch_weight_decay=decay("DP-SGD", True),
                                       dp_sgd_pretrained_weight_decay=decay("DP-SGD", False))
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


def result_conditions(frame):
    conditions = ALL_CONDITIONS if "oversampled" in set(frame.condition) else CONDITIONS
    require(set(frame.condition) == set(conditions), "Unknown or incomplete ablation conditions")
    return conditions


def validate_grid(frame, repeats, conditions):
    expected = {(r, c, m) for r in range(1, repeats + 1) for c in conditions for m in METHODS}
    actual = set(frame[["repeat", "condition", "method"]].itertuples(index=False, name=None))
    require(len(frame) == len(expected) and actual == expected, "Incomplete or duplicate ablation rows")
    require(frame[tables.METRICS].apply(lambda col: col.between(0, 1)).all().all(), "Invalid ablation scores")


def read_previous(input_path, controls, config):
    """Reuse the original three conditions; verify them against main-study controls."""
    path = Path(input_path)
    path = path / "ablation_results.csv" if path.is_dir() else path
    frame = pd.read_csv(path, float_precision="round_trip")
    if list(frame.columns) == ["condition", *tables.LEGACY_COLUMNS, *WEIGHT_COLUMNS]:
        frame = tables.add_legacy_regularization(frame)[["condition", *tables.COLUMNS, *WEIGHT_COLUMNS]]
    require(list(frame.columns) == ["condition", *tables.COLUMNS, *WEIGHT_COLUMNS],
            "Expected the original three-condition ablation_results.csv")
    validate_grid(frame, config.repeats, CONDITIONS)
    keys = ["repeat", "condition", "method"]
    old_controls = frame.loc[frame.condition.isin(CONDITIONS[:2])].set_index(keys).sort_index()
    main_controls = controls.set_index(keys).sort_index()
    require(old_controls.index.equals(main_controls.index), "Previous ablation control keys differ")
    require(old_controls[tables.REGULARIZATION].eq(main_controls[tables.REGULARIZATION]).all().all(),
            "Previous ablation control regularization settings differ from main-study results")
    # CSV serialization may introduce tiny floating-point differences.
    try:
        pd.testing.assert_frame_equal(old_controls[main_controls.columns], main_controls,
                                      check_dtype=False, rtol=1e-12, atol=1e-14)
    except AssertionError as exc:
        raise ValueError("Previous ablation controls differ from main-study results") from exc
    require(old_controls[WEIGHT_COLUMNS].eq(1).all().all(), "Invalid prior control loss weights")
    weighted = frame.loc[frame.condition.eq("reweighted")].set_index(["repeat", "method"]).sort_index()
    low = frame.loc[frame.condition.eq("low_prevalence")].set_index(["repeat", "method"]).sort_index()
    baseline = frame.loc[frame.condition.eq("baseline")].set_index(["repeat", "method"]).sort_index()
    require(weighted[tables.REGULARIZATION].eq(low[tables.REGULARIZATION]).all().all(),
            "Previous reweighted regularization settings differ from low-prevalence controls")
    fixed = [c for c in tables.COLUMNS if c not in ("repeat", "method", *tables.METRICS, "epsilon_achieved")]
    try:
        pd.testing.assert_frame_equal(weighted[fixed], low[fixed], check_dtype=False, rtol=1e-12, atol=1e-14)
    except AssertionError as exc:
        raise ValueError("Previous reweighted settings differ from low-prevalence controls") from exc
    p0 = baseline.source_readmission_count / baseline.source_size
    p1 = low.source_readmission_count / low.source_size
    require(p0.between(0, 1, inclusive="neither").all() and p1.between(0, 1, inclusive="neither").all(),
            "Previous cohorts must contain both classes")
    require(np.allclose(weighted.negative_weight, (1-p0)/(1-p1), rtol=1e-12, atol=1e-14) and
            np.allclose(weighted.positive_weight, p0/p1, rtol=1e-12, atol=1e-14), "Invalid prior loss weights")
    dp = weighted.loc[weighted.index.get_level_values("method") == "DP-SGD"]
    require(dp.epsilon_achieved.gt(0).all() and dp.epsilon_achieved.le(EPSILON).all(),
            "Invalid prior achieved privacy budget")
    return frame.assign(negative_sampling_weight=1., positive_sampling_weight=1.)


def paired_summary(frame):
    conditions = result_conditions(frame)
    comparisons = [("low_minus_baseline", "low_prevalence", "baseline"),
                   ("reweighted_minus_low", "reweighted", "low_prevalence"),
                   ("reweighted_minus_baseline", "reweighted", "baseline")]
    if "oversampled" in conditions:
        comparisons += [("oversampled_minus_low", "oversampled", "low_prevalence"),
                        ("oversampled_minus_reweighted", "oversampled", "reweighted"),
                        ("oversampled_minus_baseline", "oversampled", "baseline")]
    rows = []
    for method in METHODS:
        paired = frame.loc[frame.method.eq(method)].pivot(index="repeat", columns="condition", values="auprc")
        require(set(paired.columns) == set(conditions) and not paired.isna().any().any(), "Incomplete ablation pairs")
        for name, left, right in comparisons:
            values = paired[left] - paired[right]
            mean, half = interval(values)
            rows.append(dict(method=method, comparison=name, n=len(values), mean=mean,
                             ci_low=mean-half, ci_high=mean+half))
    return pd.DataFrame(rows)


def plot_auprc(frame, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    conditions = result_conditions(frame)
    combined = "oversampled" in conditions
    fig, ax = plt.subplots(figsize=(7.6 if combined else 6.4, 4.2), layout="constrained")
    x = np.arange(len(conditions))
    for method, offset, color in zip(METHODS, (-.08, .08), ("#555555", "#2878B5"), strict=True):
        means, halves = zip(*(interval(frame.loc[frame.method.eq(method) & frame.condition.eq(c), "auprc"])
                              for c in conditions))
        ax.errorbar(x + offset, means, yerr=halves, fmt="o" if combined else "o-", color=color, capsize=4,
                    label=method if method == "SGD" else "DP-SGD (ε = 5)")
    prevalence = frame.assign(prevalence=100 * frame.source_readmission_count / frame.source_size)
    p0 = prevalence.loc[prevalence.condition.eq(CONDITIONS[0]), "prevalence"].mean()
    p1 = prevalence.loc[prevalence.condition.eq(CONDITIONS[1]), "prevalence"].mean()
    labels = [f"Baseline\n({p0:.1f}%)", f"Low prevalence\n({p1:.1f}%)", f"Reweighted\n({p1:.1f}%)"]
    if combined:
        labels.append(f"Oversampled\n({p1:.1f}% unique)")
    ax.set_xticks(x, labels)
    ax.set_ylabel("Target AUPRC")
    ax.set_title("Effect of source class balancing on target AUPRC" if combined else
                 "Effect of source class reweighting on target AUPRC")
    ax.grid(axis="y", alpha=.2)
    ax.legend(frameon=False)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def train_repeat(repeat, plan, low, *, source, target, test, masks, ordinary, private, oversample=False):
    from .training.run import run_repeat
    from .training.train import prevalence_weights

    baseline, _ = plan
    weights = prevalence_weights(source["y"][baseline].mean(dtype=np.float64),
                                 source["y"][low].mean(dtype=np.float64))
    condition = ("readmission", LEVEL, low, None, weights) if oversample else ("readmission", LEVEL, low, weights)
    rows = run_repeat(repeat, plan, source, target, test, masks, ordinary, (private,), source_condition=condition)
    negative, positive = weights
    if oversample:
        return [{**row, "condition": "oversampled", "negative_weight": 1., "positive_weight": 1.,
                 "negative_sampling_weight": negative, "positive_sampling_weight": positive} for row in rows]
    return [{**row, "condition": CONDITIONS[2], "negative_weight": negative, "positive_weight": positive}
            for row in rows]


def initialize_worker(repeat_fn):
    from .training.model import configure_cpu

    global _worker_repeat
    configure_cpu()
    _worker_repeat = repeat_fn


def worker_repeat(repeat, plan, low):
    return _worker_repeat(repeat, plan, low)


def train_repeats(repeat_fn, plans, cohorts, workers, progress, *, label="reweighted"):
    pending = [(repeat, plan, low) for repeat, (plan, low) in enumerate(zip(plans, cohorts, strict=True), 1)]
    rows = []
    workers = min(workers, len(pending))
    progress(f"Running {len(pending)} {label} repeats with {workers} CPU worker(s)…")
    if workers == 1:
        from .training.model import configure_cpu

        configure_cpu()
        for repeat, plan, low in pending:
            rows.extend(repeat_fn(repeat, plan, low))
            progress(f"Completed {label} repeat {repeat}/{len(pending)}")
        return rows

    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[name] = "1"
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn"),
                             initializer=initialize_worker, initargs=(repeat_fn,)) as executor:
        futures = {executor.submit(worker_repeat, *job): job[0] for job in pending}
        try:
            for future in as_completed(futures):
                rows.extend(future.result())
                progress(f"Completed {label} repeat {futures[future]}/{len(pending)}")
        finally:
            for future in futures:
                future.cancel()
    return rows


def run(input_path, output, config_path, records=None, *, workers=DEFAULT_ABLATION_WORKERS, progress=print, oversampling_from=None):
    require(type(workers) is int and workers > 0, "workers must be a positive integer")
    output = Path(output).resolve()
    require(not output.exists() or (output.is_dir() and not any(output.iterdir())),
            "Choose a new or empty ablation output directory")
    config = load_config(config_path)
    controls, ordinary, private = controls_and_settings(input_path, config)
    oversample = oversampling_from is not None
    previous = read_previous(oversampling_from, controls, config) if oversample else None
    records = DEFAULT_RECORDS if records is None else records
    progress("Reconstructing main-study cohorts (no hyperparameter tuning)…")
    arrays, masks = prepare_splits(records, file_hash(records), config)
    source, target, test = (arrays[name] for name in ("source_pool", "target_train", "target_test"))
    plans = plan_swaps(source["y"], masks, config)
    cohorts = check_cohorts(controls, plans, arrays, masks, config)
    controls = controls.assign(negative_weight=1., positive_weight=1.)
    repeat_fn = partial(train_repeat, source=source, target=target, test=test, masks=masks,
                        ordinary=ordinary, private=private, oversample=oversample)
    new = train_repeats(repeat_fn, plans, cohorts, workers, progress,
                        label="oversampled" if oversample else "reweighted")
    reused = previous if oversample else controls
    frame = pd.concat([reused, pd.DataFrame(new)], ignore_index=True)
    validate_grid(frame, config.repeats, ALL_CONDITIONS if oversample else CONDITIONS)
    frame = frame[["condition", *tables.COLUMNS, *WEIGHT_COLUMNS, *(SAMPLING_COLUMNS if oversample else [])]]
    frame = frame.sort_values(["repeat", "condition", "method"])
    summary = paired_summary(frame)
    output.mkdir(parents=True, exist_ok=True)
    for name, data in (("ablation_results.csv", frame), ("paired_auprc.csv", summary)):
        with atomic_output(output / name) as temporary:
            data.to_csv(temporary, index=False)
    with atomic_output(output / "ablation_auprc.png") as temporary:
        plot_auprc(frame, temporary)
    return {"new_pretraining_runs": config.repeats, "new_target_runs": len(new),
            "reused_target_runs": len(reused), "output": str(output)}
