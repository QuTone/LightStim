"""Command line interface for LightStim Evaluation."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path

from lightstim.simulation.simulator_backend import DEFAULT_SAMPLER, SAMPLER_BACKENDS

from . import Evaluation
from ._stages import DecisionStage


def _indices(text: str):
    return [int(i) for i in text.split(",")]


def _qubit_counts(text):
    return _indices(text) if "," in text else int(text)


def _stage(text):
    end, rate = text.split("=")
    return int(end), float(rate)


def _decision_stage(text):
    tag, separator, group = text.partition("=")
    if not tag.strip() or (separator and not group.strip()):
        raise argparse.ArgumentTypeError("expected TICK_TAG or TICK_TAG=GROUP")
    return DecisionStage(tag, postselect_detectors=group or None)


def _stage_audits(data, report):
    if not report.stages:
        data.pop("stages")
        return
    data["stages"] = [stage.to_dict() for stage in report.stages]


def _detectors(text: str):
    try:
        return _observables(text)
    except ValueError:
        # Evaluation validates the "all" selector and named groups against the circuit.
        return text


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
    selection = common.add_mutually_exclusive_group()
    selection.add_argument("--postselect-detectors", type=_detectors, metavar="tagged|all|none|GROUP|IDS",
                           help="tagged (default), all, none, a group name or comma-separated IDs")
    selection.add_argument("--decision-stage", action="append", type=_decision_stage, metavar="TICK_TAG[=GROUP]",
                           help="repeat in circuit order to check post-select groups at named TICKs. "
                                "The group defaults to the TICK tag.")
    common.add_argument("--postselect-observables", type=_observables, default="tagged",
                        metavar="tagged|none|IDS", help="tagged (default), none or comma-separated raw observable IDs")
    visibility = common.add_mutually_exclusive_group()
    visibility.add_argument("--available-measurements", type=int, metavar="N",
                            help="only the first N records are available for hard postselection")
    visibility.add_argument("--available-records", type=lambda s: [] if s == "none" else _indices(s),
                            metavar="none|IDS", help="comma-separated record IDs available for hard postselection")
    common.add_argument("--target-observables", type=_indices, metavar="IDS",
                        help="comma-separated target observable IDs (default: all declared)")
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
    run.add_argument("--decoder", default="pymatching", help="decoder name, or none to count raw flips")
    run.add_argument("--seed", type=int, default=0)
    run.add_argument("--batch-size", type=int, default=10_000)
    resources = actions.add_parser("resources", help="estimate ticks and occupied qubit-ticks without sampling")
    resources.add_argument("circuit", type=Path)
    cutoff = resources.add_mutually_exclusive_group()
    cutoff.add_argument("--until", metavar="end|live_boundary|TAG",
                        help="stop at the circuit end (default), the live marker or a unique TICK tag")
    cutoff.add_argument("--until-tick", type=int, dest="until", metavar="INDEX",
                        help="stop at a zero-based TICK index in execution order")
    resources.add_argument("--active-qubits", type=_qubit_counts, metavar="COUNTS",
                           help="occupied qubits, constant or comma-separated counts per tick")
    rates = resources.add_mutually_exclusive_group()
    rates.add_argument("--acceptance-rate", type=float, help="probability of success after a full run")
    rates.add_argument("--stage-acceptance", action="append", type=_stage, metavar="END=RATE",
                       help="repeat for each early-stop stage, with cumulative ticks and conditional pass rate")
    args = parser.parse_args(argv)
    if args.action == "resources":
        try:
            report = Evaluation.from_stim(args.circuit).estimate_resources(
                until="end" if args.until is None else args.until, active_qubits=args.active_qubits,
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
            evaluation_mode=args.evaluation_mode,
            available_measurements=args.available_measurements, available_records=args.available_records,
            stages=tuple(args.decision_stage or ()),
        )
        if args.action == "verify":
            report = evaluation.verify()
            data = asdict(report)
            _stage_audits(data, report)
            print(json.dumps(data, allow_nan=False))
            return int(report.direct_postselection.status == "violation"
                       or any(stage.status == "violation" for stage in report.stages))
        result = evaluation.run(
            shots=args.shots, seed=args.seed, batch_size=args.batch_size,
            decoder=None if args.decoder == "none" else args.decoder, sampler=args.sampler,
        )
        data = asdict(result)
        _stage_audits(data["verification"], result.verification)
        if result.stages:
            data["stages"] = [stage.to_dict() for stage in result.stages]
        else:
            data.pop("stages")
        if result.verification.evaluation_mode == "live":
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
