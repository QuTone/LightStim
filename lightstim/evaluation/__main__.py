"""Command line interface for LightStim Evaluation."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path

from . import Evaluation


def _indices(text: str):
    return [int(i) for i in text.split(",")]


def _detectors(text: str):
    return text if text == "all" else _observables(text)


def _observables(text: str):
    if text == "tagged":
        return text
    return [] if text == "none" else _indices(text)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m lightstim.evaluation",
                                     description="LightStim Evaluation for an annotated .stim file")
    actions = parser.add_subparsers(dest="action", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("circuit", type=Path)
    common.add_argument("--postselect-detectors", type=_detectors, default="tagged",
                        metavar="tagged|all|none|IDS", help="tagged (default), all, none or comma-separated IDs")
    common.add_argument("--postselect-observables", type=_observables, default="tagged",
                        metavar="tagged|none|IDS", help="tagged (default), none or comma-separated raw observable IDs")
    common.add_argument("--available-measurements", type=int, metavar="N",
                        help="only the first N records are available for hard postselection")
    common.add_argument("--target-observables", type=_indices, metavar="IDS",
                        help="comma-separated scoring IDs (default: all declared)")
    common.add_argument("--observable-failure-mode", choices=("any", "parity"), default="any")
    actions.add_parser("verify", parents=[common], help="check annotations and selection without sampling")
    coverage = actions.add_parser("verify-completeness", help="audit all fixed-input parity relations")
    coverage.add_argument("circuit", type=Path)
    compare = actions.add_parser("compare-spaces", help="compare annotations on aligned circuits")
    compare.add_argument("left", type=Path)
    compare.add_argument("right", type=Path)
    run = actions.add_parser("run", parents=[common], help="verify, then sample a fixed number of attempts")
    run.add_argument("--shots", type=int, required=True)
    run.add_argument("--sampler", default="stim", choices=("stim", "clifft"))
    run.add_argument("--decoder", default="pymatching", help="decoder name, or none to score raw flips")
    run.add_argument("--seed", type=int, default=0)
    run.add_argument("--batch-size", type=int, default=10_000)
    args = parser.parse_args(argv)
    try:
        if args.action == "verify-completeness":
            coverage_report = Evaluation.from_stim(args.circuit).verify_completeness()
            print(json.dumps(asdict(coverage_report), allow_nan=False))
            return int(not coverage_report.complete)
        if args.action == "compare-spaces":
            comparison = Evaluation.from_stim(args.left).compare_spaces(args.right)
            data = asdict(comparison)
            for name in ("detectors", "observables", "joint", "logical"):
                if data[name] is not None:
                    data[name]["equivalent"] = getattr(comparison, name).equivalent
            print(json.dumps(data, allow_nan=False))
            if comparison.equivalent is None:
                return 2
            return int(not comparison.equivalent)
        evaluation = Evaluation.from_stim(
            args.circuit, postselect_detectors=args.postselect_detectors,
            postselect_observables=args.postselect_observables,
            target_observables=args.target_observables,
            observable_failure_mode=args.observable_failure_mode,
            available_measurements=args.available_measurements,
        )
        if args.action == "verify":
            report = evaluation.verify()
            print(json.dumps(asdict(report), allow_nan=False))
            return int(report.direct_postselection.status == "violation")
        result = evaluation.run(
            shots=args.shots, seed=args.seed, batch_size=args.batch_size,
            decoder=None if args.decoder == "none" else args.decoder, sampler=args.sampler,
        )
        data = asdict(result)
        data["metrics"].update(
            acceptance_rate=result.metrics.acceptance_rate,
            logical_error_rate=result.metrics.logical_error_rate,
        )
        print(json.dumps(data, allow_nan=False))
    except (ValueError, OSError, ImportError, RuntimeError, OverflowError) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
