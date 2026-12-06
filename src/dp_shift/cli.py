"""Run the signed source-shift study or plot saved results."""

import argparse
from pathlib import Path
import sys

from .config import DEFAULT_ABLATION_WORKERS, DEFAULT_CONFIG


DEFAULT_OUTPUT = "results/signed_source_shift"


def parser():
    cli = argparse.ArgumentParser(prog="dp-shift", description=__doc__)
    commands = cli.add_subparsers(dest="command", required=True)
    experiment = commands.add_parser("experiment", help="Run the signed study and write results.csv")
    experiment.add_argument("--output", default=DEFAULT_OUTPUT)
    experiment.add_argument("--config", default=DEFAULT_CONFIG)
    experiment.add_argument("--records", help="Input patient records CSV")
    experiment.add_argument("--workers", type=int, default=1, help="Number of CPU workers for repeats")
    ablation = commands.add_parser("ablation", help="Run the source-prevalence class balancing ablation")
    ablation.add_argument("--input", required=True, help="Completed main results directory or results.csv")
    ablation.add_argument("--output", default="results/prevalence_ablation")
    ablation.add_argument("--oversampling-from", help="Existing three-condition ablation directory or CSV; run only oversampling")
    ablation.add_argument("--config", default=DEFAULT_CONFIG)
    ablation.add_argument("--records", help="Same input patient records CSV as the main experiment")
    ablation.add_argument("--workers", type=int, default=DEFAULT_ABLATION_WORKERS, help="Number of CPU workers for repeats")
    diagnostic = commands.add_parser("overfitting", help="Log source-only training and validation AUROC")
    diagnostic.add_argument("--input", required=True, help="Completed main results directory or results.csv")
    diagnostic.add_argument("--output", default="results/overfitting")
    diagnostic.add_argument("--config", default=DEFAULT_CONFIG)
    diagnostic.add_argument("--records", help="Same input patient records CSV as the main experiment")
    diagnostic.add_argument("--repeats", type=int, default=5, help="Use first N paired repeats (default: 5)")
    diagnostic.add_argument("--workers", type=int, default=DEFAULT_ABLATION_WORKERS)
    plot = commands.add_parser("plot", help="Create research plots and AUPRC/AUROC slide figures")
    plot.add_argument("--input", required=True, help="Signed results directory or results.csv")
    plot.add_argument("--output", type=Path, help="Figure directory")
    paper = commands.add_parser("paper-figures", help="Create paper figures from saved results")
    paper.add_argument("--input", required=True, help="Main results directory or results.csv")
    paper.add_argument("--ablation", required=True, help="Combined ablation directory or ablation_results.csv")
    paper.add_argument("--overfitting", required=True, help="Overfitting directory or learning_curves.csv")
    paper.add_argument("--output", type=Path, default=Path("results/paper_figures"), help="Figure directory")
    return cli


def main(argv=None):
    args = parser().parse_args(argv)

    def progress(message):
        print(f"[{args.command}] {message}", flush=True)

    try:
        if args.command == "experiment":
            from .sweep import run
            result = run(args.output, args.config, args.records, workers=args.workers, progress=progress)
        elif args.command == "ablation":
            from .ablation import run
            result = run(args.input, args.output, args.config, args.records, workers=args.workers, progress=progress,
                         oversampling_from=args.oversampling_from)
        elif args.command == "overfitting":
            from .overfitting import run
            result = run(args.input, args.output, args.config, args.records, repeats=args.repeats,
                         workers=args.workers, progress=progress)
        elif args.command == "paper-figures":
            from .evaluation import paper
            result = paper.run(args.input, args.ablation, args.overfitting, args.output, progress=progress)
        else:
            from .evaluation import plots, slides
            result = plots.run(args.input, args.output, progress=progress)
            slide_result = slides.run(args.input, Path(result["output"]), progress=progress)
            result["figures"] += slide_result["figures"]
        print("\n" + args.command.upper() + " COMPLETE", flush=True)
        for label, value in result.items():
            print(f"  {label.replace('_', ' ').capitalize():<20} {value}", flush=True)
    except (ValueError, OSError, KeyError, RuntimeError, AssertionError, ImportError) as error:
        print(f"\n{args.command.upper()} FAILED: {error}", file=sys.stderr)
        raise SystemExit(1) from None
    except KeyboardInterrupt:
        print(f"\n{args.command.upper()} INTERRUPTED", file=sys.stderr)
        raise SystemExit(130) from None
