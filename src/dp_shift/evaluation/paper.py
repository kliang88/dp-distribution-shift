"""Four publication figures using absolute scores from the saved experiment CSVs."""

from pathlib import Path

import numpy as np
import pandas as pd

from dp_shift.ablation import ALL_CONDITIONS, EPSILON, LEVEL, METHODS, validate_grid
from dp_shift.data.utils import atomic_output, file_hash, read_json, require
from dp_shift.overfitting import CURVE_METADATA, checkpoint_epochs
from . import tables
from .plots import plt  # reuse the existing headless matplotlib setup
from .summarize import interval


METHOD_COLORS = {"SGD": "#D95F02", "DP-SGD": "#2166AC"}
CONDITION_COLORS = ("#238443", "#7B3294", "#D97706", "#2166AC")
CONDITION_LABELS = ("Unshifted", "Low prevalence", "Low prevalence + reweighting",
                    "Low prevalence + oversampling")
SHIFT_LABELS = (
    ("readmission", "Readmission prevalence", "Source readmission prevalence (%)"),
    ("age", "Age distribution", "Source patients aged 70+ (%)"),
    ("complexity", "Clinical complexity", "Source patients with ≥2 distinct\ndiagnosis categories (%)"),
    ("circulatory", "Primary diagnosis", "Source patients with circulatory\nprimary diagnosis (%)"),
)
STYLE = {"font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10,
         "axes.spines.top": False, "axes.spines.right": False,
         "legend.fontsize": 9, "savefig.facecolor": "white"}


def csv_path(path, filename):
    path = Path(path)
    return path / filename if path.is_dir() else path


def read_inputs(input_path, ablation_path, overfitting_path, *, progress=print):
    main_path = tables.results_path(input_path)
    curve_path = csv_path(overfitting_path, "learning_curves.csv")
    metadata_path = curve_path.with_name(CURVE_METADATA)
    has_metadata = metadata_path.exists()
    if has_metadata:
        metadata = read_json(metadata_path)
        require(isinstance(metadata, dict) and isinstance(metadata.get("main_results_sha256"), str),
                "Invalid learning curve provenance metadata")
        main_hash = file_hash(main_path)
        require(metadata["main_results_sha256"] == main_hash,
                "Learning curves were generated from different main results")
    main = tables.read(main_path)
    if has_metadata:
        require(file_hash(main_path) == main_hash, "Main results changed while reading them")
    require(main.epsilon.eq(EPSILON).any() and main.shift_pp.eq(LEVEL).any(),
            "Paper figures require the epsilon=5 and -8 pp main-study conditions")
    ablation = pd.read_csv(csv_path(ablation_path, "ablation_results.csv"), float_precision="round_trip")
    if not set(tables.REGULARIZATION).intersection(ablation.columns):
        ablation = tables.add_legacy_regularization(ablation)
    validate_grid(ablation, int(main.repeat.max()), ALL_CONDITIONS)
    require(ablation.loc[ablation.method.eq("SGD"), "epsilon"].isna().all() and
            ablation.loc[ablation.method.eq("DP-SGD"), "epsilon"].eq(EPSILON).all(),
            "Ablation must use SGD and DP-SGD at epsilon=5")

    # Confirm that the reused ablation controls belong to this main experiment,
    # including the recorded regularization settings.
    controls = main.loc[(main.shift_type.eq("baseline") |
                         (main.shift_type.eq("readmission") & main.shift_pp.eq(LEVEL))) &
                        (main.method.eq("SGD") | main.epsilon.eq(EPSILON))].copy()
    controls["condition"] = np.where(controls.shift_type.eq("baseline"), "baseline", "low_prevalence")
    keys = ["repeat", "condition", "method"]
    expected = controls.set_index(keys).sort_index()
    actual = ablation.loc[ablation.condition.isin(ALL_CONDITIONS[:2])].set_index(keys).sort_index()
    try:
        pd.testing.assert_frame_equal(actual[expected.columns], expected, check_dtype=False,
                                      rtol=1e-12, atol=1e-14)
    except AssertionError as error:
        raise ValueError("Ablation controls differ from the supplied main results") from error
    low = ablation.loc[ablation.condition.eq("low_prevalence")].set_index(["repeat", "method"]).sort_index()
    for condition in ALL_CONDITIONS[2:]:
        balanced = ablation.loc[ablation.condition.eq(condition)].set_index(["repeat", "method"]).sort_index()
        fixed = [*tables.SOURCE, *tables.REGULARIZATION, *tables.TARGET, "seed"]
        try:
            pd.testing.assert_frame_equal(balanced[fixed], low[fixed], check_dtype=False,
                                          rtol=1e-12, atol=1e-14)
        except AssertionError as error:
            raise ValueError(f"{condition} settings differ from the low-prevalence controls") from error

    curves = pd.read_csv(curve_path)
    keys = ["repeat", "condition", "epoch"]
    repeats = sorted(curves.repeat.unique())
    source_epochs = main.loc[main.shift_type.eq("baseline"), "source_epochs"].unique()
    require(len(source_epochs) == 1, "Inconsistent main-study source epochs")
    epochs = checkpoint_epochs(int(source_epochs[0]))
    expected = {(r, c, e) for r in repeats for c in ALL_CONDITIONS for e in epochs}
    actual = set(curves[keys].itertuples(index=False, name=None))
    require(len(repeats) >= 2 and set(repeats).issubset(set(main.repeat)) and
            len(curves) == len(actual) and actual == expected,
            "Incomplete or incompatible learning curve grid")
    require(curves[["train_auroc", "validation_auroc"]].apply(lambda col: col.between(0, 1)).all().all(),
            "Invalid learning curve AUROC")
    if not has_metadata:
        progress("Learning curve provenance could not be verified because metadata is missing")
    return main, ablation, curves


def style_axis(axis, ylabel="Test AUPRC"):
    axis.set_ylabel(ylabel)
    axis.grid(axis="y", alpha=.18)
    axis.set_axisbelow(True)


def series(axis, x, groups, color, label, *, linestyle="-", marker="o", linewidth=1.6,
           zorder=2):
    means, halves = np.asarray([interval(values) for values in groups]).T
    axis.errorbar(x, means, yerr=None if np.isnan(halves).all() else halves,
                  color=color, label=label, linestyle=linestyle, marker=marker,
                  linewidth=linewidth, markersize=4, capsize=3, zorder=zorder)


def legend(figure, handles, labels, ncol=2):
    # Reserve a dedicated outside row for the shared legend.
    figure.legend(handles, labels, loc="outside upper center", ncol=ncol, frameon=False)


def save(figure, output, name):
    try:
        with atomic_output(output / f"{name}.png") as temporary:
            figure.savefig(temporary, dpi=300, bbox_inches="tight")
    finally:
        plt.close(figure)


def pretraining_groups(main, condition, metric="auprc"):
    """One score per repeat/method/budget; average shifted conditions within repeat."""
    mask = (main.shift_type.isin([kind for kind, _, _ in SHIFT_LABELS]) if condition == "shifted"
            else main.shift_type.eq(condition))
    return (main.loc[mask].groupby(["repeat", "method", "epsilon"], dropna=False, as_index=False)
            [metric].mean())


def pretraining(main, metric="auprc"):
    budgets = sorted(main.epsilon.dropna().unique())
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.8), sharey=True, layout="constrained")
    scratch = pretraining_groups(main, "scratch", metric)
    for ax, condition, title in zip(axes, ("baseline", "shifted"),
                                    ("A. Unshifted pretraining", "B. Shifted pretraining (average)")):
        pretrained = pretraining_groups(main, condition, metric)
        for frame, label, linestyle in ((pretrained, "pretrained", "-"), (scratch, "from scratch", "--")):
            dp = frame.loc[frame.method.eq("DP-SGD")]
            series(ax, budgets, [dp.loc[dp.epsilon.eq(e), metric] for e in budgets],
                   METHOD_COLORS["DP-SGD"], f"DP-SGD, {label}", linestyle=linestyle)
            # SGD has no privacy budget. Show its mean as a horizontal reference,
            # with a confidence band, not as separate observations at each epsilon.
            mean, half = interval(frame.loc[frame.method.eq("SGD"), metric])
            ax.axhline(mean, color=METHOD_COLORS["SGD"], linestyle=linestyle,
                       linewidth=1.5, label=f"SGD, {label}")
            if np.isfinite(half):
                ax.axhspan(mean-half, mean+half, color=METHOD_COLORS["SGD"], alpha=.08, linewidth=0)
        ax.set_title(title)
        ax.set_xlabel("Privacy budget (ε)")
        ax.set_xticks(budgets)
        style_axis(ax, f"Test {metric.upper()}")
    axes[1].set_ylabel("")
    handles, labels = axes[0].get_legend_handles_labels()
    legend(fig, handles, labels, ncol=2)
    return fig


def source_shift(main):
    selected = main.loc[main.method.eq("SGD") | main.epsilon.eq(EPSILON)]
    fig, axes = plt.subplots(2, 2, figsize=(8.6, 6.2), sharey=True, layout="constrained")
    for i, (ax, (kind, title, xlabel)) in enumerate(zip(axes.flat, SHIFT_LABELS)):
        data = selected.loc[selected.shift_type.isin(["baseline", kind])].copy()
        data["proportion"] = 100 * data[f"source_{kind}_count"] / data.source_size
        proportions = data.groupby("shift_pp").proportion.mean().sort_index()
        ax.axvline(proportions.loc[0], color="#999999", linestyle=":", linewidth=1.2,
                   label="Unshifted source")
        for method in METHODS:
            rows = data.loc[data.method.eq(method)]
            label = method if method == "SGD" else f"DP-SGD (ε = {EPSILON:g})"
            series(ax, proportions.to_numpy(), [rows.loc[rows.shift_pp.eq(level), "auprc"]
                                                  for level in proportions.index], METHOD_COLORS[method], label)
        ax.set_title(f"{'ABCD'[i]}. {title}")
        ax.set_xlabel(xlabel)
        ax.set_xticks(proportions.to_numpy()[::2], [f"{p:.1f}" for p in proportions.to_numpy()[::2]])
        style_axis(ax)
        if i % 2:
            ax.set_ylabel("")
    legend(fig, *axes[0, 0].get_legend_handles_labels(), ncol=3)
    return fig


def class_balancing(main, ablation):
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2), layout="constrained")
    x = np.arange(len(ALL_CONDITIONS))
    prevalence = 100 * ablation.source_readmission_count / ablation.source_size
    p0, p1 = [prevalence.loc[ablation.condition.eq(c)].mean() for c in ALL_CONDITIONS[:2]]
    tick_labels = [f"Unshifted\n({p0:.1f}%)", f"Low prevalence\n({p1:.1f}%)",
                   "Low prevalence\n+ reweighting", "Low prevalence\n+ oversampling"]
    for ax, metric in zip(axes, ("auprc", "auroc")):
        for method, offset in zip(METHODS, (-.19, .19)):
            rows = ablation.loc[ablation.method.eq(method)]
            means, halves = np.asarray([interval(rows.loc[rows.condition.eq(c), metric])
                                        for c in ALL_CONDITIONS]).T
            label = method if method == "SGD" else f"DP-SGD (ε = {EPSILON:g})"
            ax.bar(x + offset, means, width=.34, yerr=halves, capsize=3,
                   color=METHOD_COLORS[method], label=label, alpha=.88,
                   error_kw={"elinewidth": 1, "capthick": 1})
            scratch = main.loc[main.shift_type.eq("scratch") & main.method.eq(method)]
            if method == "DP-SGD":
                scratch = scratch.loc[scratch.epsilon.eq(EPSILON)]
            ax.axhline(scratch[metric].mean(), color=METHOD_COLORS[method], linestyle="--",
                       linewidth=1.5, label=f"{method} from scratch")
        ax.set_xticks(x, tick_labels)
        ax.set_xlabel("Source pretraining condition")
        ax.set_ylim(bottom=0)
        style_axis(ax, f"Test {metric.upper()}")
    legend(fig, *axes[0].get_legend_handles_labels(), ncol=2)
    return fig


def learning_curves(curves):
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.8), layout="constrained")
    epochs = sorted(curves.epoch.unique())
    for ax, metric, title in zip(axes, ("train_auroc", "validation_auroc"),
                                 ("A. Source training", "B. Held-out public validation")):
        for zorder, (condition, label, color) in enumerate(
            zip(ALL_CONDITIONS, CONDITION_LABELS, CONDITION_COLORS), start=2
        ):
            rows = curves.loc[curves.condition.eq(condition)]
            series(ax, epochs, [rows.loc[rows.epoch.eq(e), metric] for e in epochs],
                   color, label, linewidth=1.0, zorder=zorder)
        ax.set_title(title)
        ax.set_xlabel("Pretraining epoch")
        ax.set_xticks(epochs)
        style_axis(ax, "AUROC")
    axes[0].set_ylim(min(.45, axes[0].get_ylim()[0]), 1.0)
    legend(fig, *axes[0].get_legend_handles_labels(), ncol=2)
    return fig


def run(input_path, ablation_path, overfitting_path, output, *, progress=print):
    main, ablation, curves = read_inputs(input_path, ablation_path, overfitting_path, progress=progress)
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    with plt.rc_context(STYLE):
        for name, plot, args in (
            ("figure_1_pretraining", pretraining, (main,)),
            ("figure_2_source_shift", source_shift, (main,)),
            ("figure_3_class_balancing", class_balancing, (main, ablation)),
            ("figure_4_learning_curves", learning_curves, (curves,)),
            ("figure_5_pretraining_auroc", pretraining, (main, "auroc")),
        ):
            save(plot(*args), output, name)
            progress(f"Saved {name}.png")
    return {"figures": 5, "output": str(output)}
