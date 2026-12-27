"""Command line interface for LightStim Evaluation."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path

from lightstim.simulation.simulator_backend import DEFAULT_SAMPLER, SAMPLER_BACKENDS

from . import Evaluation


def _indices(text: str):
    return [int(i) for i in text.split(",")]


def _profile(text, convert):
    return [convert(v) for v in text.split(",")] if "," in text else convert(text)


def _stage(text):
    end, rate = text.split("=")
    return int(end), float(rate)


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
    common.add_argument("--evaluation-mode", choices=("diagnostic", "live"), default="diagnostic",
                        help="live requires a known boundary and enforces it for postselection only")
    common.add_argument("--postselect-detectors", type=_detectors, default="tagged",
                        metavar="tagged|all|none|IDS", help="tagged (default), all, none or comma-separated IDs")
    common.add_argument("--postselect-observables", type=_observables, default="tagged",
                        metavar="tagged|none|IDS", help="tagged (default), none or comma-separated raw observable IDs")
    visibility = common.add_mutually_exclusive_group()
    visibility.add_argument("--available-measurements", type=int, metavar="N",
                            help="only the first N records are available for hard postselection")
    visibility.add_argument("--available-records", type=lambda s: [] if s == "none" else _indices(s),
                            metavar="none|IDS", help="comma-separated record IDs available for hard postselection")
    common.add_argument("--target-observables", type=_indices, metavar="IDS",
                        help="comma-separated scoring IDs (default: all declared)")
    common.add_argument("--observable-failure-mode", choices=("any", "parity"), default="any")
    actions.add_parser("verify", parents=[common], help="check annotations and selection without sampling",
                       description="Diagnostic verification reports late inputs in JSON and exits with "
                                   "status 1. Diagnostic runs still allow those inputs.")
    coverage = actions.add_parser("verify-completeness", help="audit all fixed-input parity relations")
    coverage.add_argument("circuit", type=Path)
    compare = actions.add_parser("compare-spaces", help="compare annotations on aligned circuits")
    compare.add_argument("left", type=Path)
    compare.add_argument("right", type=Path)
    run = actions.add_parser("run", parents=[common], help="verify, then sample a fixed number of attempts")
    run.add_argument("--shots", type=int, required=True)
    run.add_argument("--sampler", default=DEFAULT_SAMPLER, choices=SAMPLER_BACKENDS)
    run.add_argument("--decoder", default="pymatching", help="decoder name, or none to score raw flips")
    run.add_argument("--seed", type=int, default=0)
    run.add_argument("--batch-size", type=int, default=10_000)
    resources = actions.add_parser("resources", help="estimate time and space-time volume without sampling")
    resources.add_argument("circuit", type=Path)
    resources.add_argument("--until", choices=("end", "live_boundary"), default="end")
    resources.add_argument("--active-qubits", type=lambda s: _profile(s, int), metavar="COUNTS",
                           help="occupied qubits, constant or comma-separated counts per tick")
    resources.add_argument("--seconds-per-tick", type=lambda s: _profile(s, float), metavar="SECONDS",
                           help="duration, constant or comma-separated durations per tick")
    rates = resources.add_mutually_exclusive_group()
    rates.add_argument("--acceptance-rate", type=float, help="probability of success after a full run")
    rates.add_argument("--stage-acceptance", action="append", type=_stage, metavar="END=RATE",
                       help="repeat for each early-stop stage, with cumulative ticks and conditional pass rate")
    args = parser.parse_args(argv)
    if args.action == "resources":
        try:
            report = Evaluation.from_stim(args.circuit).estimate_resources(
                until=args.until, active_qubits=args.active_qubits, seconds_per_tick=args.seconds_per_tick,
                acceptance_rate=args.acceptance_rate, stage_acceptance=args.stage_acceptance,
            )
        except (ValueError, OSError, OverflowError) as exc:
            parser.error(str(exc))
        print(json.dumps(asdict(report), allow_nan=False))
        return 0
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
            available_measurements=args.available_measurements, available_records=args.available_records,
        )
        if args.action == "verify":
            report = evaluation.verify(evaluation_mode=args.evaluation_mode)
            print(json.dumps(asdict(report), allow_nan=False))
            return int(report.direct_postselection.status == "violation")
        result = evaluation.run(
            shots=args.shots, seed=args.seed, batch_size=args.batch_size,
            evaluation_mode=args.evaluation_mode,
            decoder=None if args.decoder == "none" else args.decoder, sampler=args.sampler,
        )
        data = asdict(result)
        if args.evaluation_mode == "live":
            data["metrics"]["scored"] = result.metrics.scored
        else:
            # Preserve the diagnostic metrics schema.
            data["metrics"].pop("unscored")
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
