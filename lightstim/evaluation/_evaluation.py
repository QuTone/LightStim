"""Verification and fixed-shot evaluation of record-annotated Stim circuits."""

from __future__ import annotations

import hashlib
import warnings
from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from reprlib import repr as short_repr
from types import EllipsisType
from typing import TYPE_CHECKING, Literal

import numpy as np
import stim

from lightstim.analysis.faults import FaultBackend
from lightstim.ir import LIVE_BOUNDARY_TAG
from lightstim.noise import NoiseInjector
from lightstim.simulation.complementary_gap import ComplementaryGap, GapRejection
from lightstim.simulation.decoder_backend import DecodeResult, DecoderConfig, SimulationPipeline, apply_post_selection
from lightstim.simulation.decoder_backend._accounting import count_decoded_batch
from lightstim.simulation.simulator_backend import DEFAULT_SAMPLER, SamplerBackend, compile_sampler
from lightstim.simulation.decoder_backend.config import _wilson_interval

from ._classification import ClassificationReport, check_classification
from ._completeness import CompletenessReport, check_completeness
from ._delivery_prefix import resolve_delivery_tick
from ._fault_tolerance import FaultToleranceReport, check_faults
from ._intent import LogicalIntent
from ._spaces import EquivalenceReport, compare_spaces
from ._records import AcceptanceAudit, RecordIndex, analyze_records, validate_indices
from ._resources import ResourceEstimate, estimate_resources
from ._stages import DecisionStage, StageAudit, StageCounter, StageCounts, measured_rates, resolve_stages

if TYPE_CHECKING:
    from lightstim.ir.experiment import QECExperiment
    from lightstim.protocols.memory import MemoryExperiment


_EvaluationMode = Literal["diagnostic", "live"]


def _validate_mode(mode: _EvaluationMode | None) -> None:
    if mode is not None and mode not in ("diagnostic", "live"):
        raise ValueError("evaluation_mode must be 'diagnostic' or 'live'")


def _circuit_digest(circuit: stim.Circuit) -> str:
    # Stim text rounds floating-point arguments. Include their full values for
    # in-memory inputs so nearby physical error rates have distinct digests.
    digest = hashlib.sha256(str(circuit).encode())

    def add_arguments(block):
        for op in block:
            if isinstance(op, stim.CircuitRepeatBlock):
                add_arguments(op.body_copy())
            elif args := op.gate_args_copy():
                digest.update(repr(args).encode())

    add_arguments(circuit)
    return digest.hexdigest()


def _inject_noise(clean: stim.Circuit, injector: NoiseInjector) -> tuple[stim.Circuit, RecordIndex]:
    if not isinstance(injector, NoiseInjector):
        raise TypeError("noise_injector must be a configured NoiseInjector")
    if clean != clean.without_noise():
        raise ValueError(
            "noise_injector requires a clean circuit without noise instructions or measurement probabilities"
        )

    # Bound REPEAT expansion before moment-aware injection and before comparing
    # schedules. A custom rule must also preserve record origins (e.g. heralds
    # become MPAD in without_noise), annotations and live boundaries.
    original = analyze_records(clean, include_arguments=True)
    noisy = injector.inject_noise(clean.copy())
    if not isinstance(noisy, stim.Circuit):
        raise TypeError("noise_injector.inject_noise must return a stim.Circuit")
    index = analyze_records(noisy, include_arguments=True)
    ideal = noisy.without_noise()
    if index != original or (ideal != clean and ideal.flattened() != clean.flattened()):
        raise ValueError("noise_injector must preserve ideal operations, measurement records and annotations")
    return noisy.copy(), index


@dataclass(frozen=True)
class CausalityReport:
    """Record availability at each acceptance decision, independent of recovery."""

    direct_postselection: AcceptanceAudit
    gap_inputs: AcceptanceAudit | None
    live_boundary: int | None
    delivery_tick: int | str | None
    delivery_measurements: int | None
    available_measurements: int | None
    available_records: tuple[int, ...] | None
    stages: tuple[StageAudit, ...] = ()

    @property
    def status(self) -> Literal["ok", "violation", "unknown"]:
        if any(stage.status == "violation" for stage in self.stages):
            return "violation"
        if self.direct_postselection.status != "ok":
            return self.direct_postselection.status
        return self.gap_inputs.status if self.gap_inputs is not None else "ok"


@dataclass(frozen=True)
class VerificationReport:
    """Ideal annotation checks and acceptance inputs for the supplied Stim circuit.

    Read causality.status for the combined verdict across all decisions.
    A declared logical intent records the requested target. Checking the
    delivered state separately requires verify_logical_intent().
    """

    source_sha256: str
    stim_version: str
    num_measurements: int
    num_detectors: int
    observable_references: dict[int, bool]
    tagged_detectors: tuple[int, ...]
    postselect_source: Literal["tagged", "all", "explicit", "stages", "group"]
    postselect_detectors: tuple[int, ...]
    overrides_tags: bool
    postselect_observables: tuple[int, ...]
    target_observables: tuple[int, ...]
    observable_failure_mode: str
    live_boundary: int | None
    available_measurements: int | None
    direct_postselection: AcceptanceAudit
    tagged_observables: tuple[int, ...] = ()
    observable_postselect_source: Literal["tagged", "explicit"] = "explicit"
    evaluation_mode: _EvaluationMode = "diagnostic"
    soft_postselection: GapRejection | None = None
    gap_inputs: AcceptanceAudit | None = None
    delivery_tick: int | str | None = None
    delivery_measurements: int | None = None
    available_records: tuple[int, ...] | None = None
    stages: tuple[StageAudit, ...] = ()
    declared_logical_intent: dict | None = None

    @property
    def causality(self) -> CausalityReport:
        """Return the audit already performed, including stages and gap inputs."""
        return CausalityReport(
            direct_postselection=self.direct_postselection, gap_inputs=self.gap_inputs,
            live_boundary=self.live_boundary, delivery_tick=self.delivery_tick,
            delivery_measurements=self.delivery_measurements,
            available_measurements=self.available_measurements, available_records=self.available_records,
            stages=self.stages,
        )

    def _summary(self) -> dict:
        """Include derived verdicts that dataclasses.asdict would omit."""
        data = asdict(self)
        data["causality_status"] = self.causality.status
        data["stages"] = [stage.to_dict() for stage in self.stages]
        if self.declared_logical_intent is None:
            data.pop("declared_logical_intent")
        else:
            data["logical_intent_status"] = "not_checked"
        return data


@dataclass(frozen=True)
class EvaluationMetrics:
    """Counts for one evaluation.

    In diagnostic mode accepted counts the final retained shots. In live
    mode it counts shots passing hard and soft selection before final recovery. A
    decoder failure discarded after acceptance then contributes to unscored.
    """

    shots: int
    accepted: int
    errors: int
    unscored: int = 0

    @property
    def scored(self) -> int:
        """Accepted shots in the logical error rate denominator."""
        return self.accepted - self.unscored

    @property
    def acceptance_rate(self) -> float:
        return self.accepted / self.shots

    @property
    def logical_error_rate(self) -> float | None:
        """Errors divided by scored shots, or None when no shot can be scored."""
        return self.errors / self.scored if self.scored else None

    def ler_interval(self, z: float = 1.96) -> tuple[float, float] | None:
        """Wilson interval among accepted shots with a prediction, for fixed independent trials."""
        return _wilson_interval(self.errors, self.scored, z)

    def _summary(self) -> dict:
        return dict(asdict(self), scored=self.scored, acceptance_rate=self.acceptance_rate,
                    logical_error_rate=self.logical_error_rate, ler_interval_95=self.ler_interval())


@dataclass(frozen=True)
class EvaluationResult:
    """One verified run. Read metrics for rates or report() for a nested summary."""

    verification: VerificationReport
    sampler: str
    decoder: DecoderConfig | None
    seed: int
    batch_size: int
    metrics: EvaluationMetrics
    stages: tuple[StageCounts, ...] = ()

    @property
    def details(self) -> dict:
        """Counts and dependencies, without storing individual sampled shots."""
        return {"stages": [row.to_dict() for row in self.stages], "verification": self.verification._summary()}

    @property
    def provenance(self) -> dict:
        """Inputs needed to interpret this particular sampling run."""
        return {
            "source_sha256": self.verification.source_sha256,
            "stim_version": self.verification.stim_version,
            "sampler": self.sampler, "seed": self.seed, "batch_size": self.batch_size,
            "decoder": asdict(self.decoder) if self.decoder is not None else None,
        }

    def report(self) -> dict:
        """Summarize the existing run without sampling or enumerating more faults."""
        return {"metrics": self.metrics._summary(), "details": self.details, "provenance": self.provenance}


class Evaluation:
    """Evaluate an annotated Stim circuit or file with fixed-shot sampling.

    Start with Evaluation(source).run(shots=256). Read result.metrics for
    counts and rates and result.verification for the automatic checks.
    Call verify() alone to inspect ideal references without sampling. Use
    verify_causality() to audit acceptance, including staged decisions.
    Coverage, role classification, delivered states and fault orders each
    require their own checks. Use SimulationPipeline for parallel sweeps.

    A string or Path names a local file. For in-memory text use stim.Circuit(text).
    Omit either selection or pass None or 'tagged' to use 'post-select'
    tags for that kind of check. Without tags this selects no checks.
    A tag on any fragment selects the final XOR for that observable ID.
    An explicit sequence replaces tags of its own kind, even when empty.
    'all' selects every detector. A detector group name selects its
    DETECTOR[post-select:<name>] annotations. Alternatively, pass ordered
    DecisionStage objects to count nested selections at their own deadlines.
    Raw observable checks and optional gap rejection run at the last stage.
    Set target_observables independently.
    A TICK[live-boundary] marks the records available for hard postselection.
    For unmarked circuits, available_measurements supplies the count starting
    with record zero. Alternatively, available_records specifies the exact
    available record IDs, e.g. when some results arrive out of order.

    Set evaluation_mode once to declare the acceptance requirement for
    verification, sampling and fault checks. It defaults to diagnostic.
    Existing per-call arguments to verify() and run() remain valid when
    they agree with the task or the task did not specify a mode.

    Set decoder once for verify_fault_tolerance() and run(). The default
    is PyMatching. Passing decoder=None disables recovery. A per-call
    decoder overrides this setting for that call only.

    Optional required_fault_distance is the minimum acceptable distance
    for fault_distance(). It does not constrain the decoder's failure order.

    A configured noise_injector can add noise once to a clean input. The
    snapshot and source_sha256 then describe the resulting in-memory circuit.

    Optional logical_intent declares a state target for separate expectation
    analysis. If it declares a delivery_tick, live acceptance must be
    decidable by then. Final recovery may still use the full record. A bare
    circuit cannot establish the logical address mapping or certify the state.
    """

    def __init__(
        self,
        source: stim.Circuit | str | Path,
        *,
        postselect_detectors: str | Sequence[int] | None = None,
        stages: Sequence[DecisionStage] = (),
        postselect_observables: Literal["tagged"] | Sequence[int] | None = None,
        target_observables: Sequence[int] | None = None,
        observable_failure_mode: Literal["any", "parity"] = "any",
        evaluation_mode: Literal["diagnostic", "live"] | None = None,
        decoder: str | DecoderConfig | None = "pymatching",
        required_fault_distance: int | None = None,
        available_measurements: int | None = None,
        available_records: Sequence[int] | None = None,
        logical_intent: LogicalIntent | Mapping | None = None,
        noise_injector: NoiseInjector | None = None,
    ):
        _validate_mode(evaluation_mode)
        self._declared_mode = evaluation_mode
        self._decoder = None if decoder is None else DecoderConfig._from_value(decoder)
        if required_fault_distance is not None and (
            type(required_fault_distance) is not int or required_fault_distance < 1
        ):
            raise ValueError("required_fault_distance must be a positive integer or None")
        self._required_fault_distance = required_fault_distance
        if isinstance(source, stim.Circuit):
            self._circuit = source.copy()
            content = None
        else:
            content = Path(source).read_bytes()
            self._circuit = stim.Circuit(content.decode("utf-8"))
        if self._circuit.num_sweep_bits:
            raise ValueError("Evaluation requires a circuit with resolved sweep bits")
        if observable_failure_mode not in ("any", "parity"):
            raise ValueError("observable_failure_mode must be 'any' or 'parity'")

        if noise_injector is not None:
            self._circuit, index = _inject_noise(self._circuit, noise_injector)
        else:
            index = analyze_records(self._circuit)
        self._sha256 = (
            hashlib.sha256(content).hexdigest()
            if content is not None and noise_injector is None else _circuit_digest(self._circuit)
        )
        self._index = index
        if isinstance(logical_intent, Mapping):
            logical_intent = LogicalIntent(**logical_intent)
        self._delivery_measurements = None
        delivery = None
        if logical_intent is not None:
            if not isinstance(logical_intent, LogicalIntent):
                raise TypeError("logical_intent must be a LogicalIntent or a mapping")
            tick = logical_intent.delivery_tick
            if tick is not None:
                delivery = resolve_delivery_tick(self._circuit, tick)
                self._delivery_measurements = index.resolve_boundary(delivery).available_measurements
        self._logical_intent = logical_intent
        if stages and postselect_detectors is not None:
            raise ValueError("Specify either stages or postselect_detectors, not both")
        if postselect_detectors is None:
            postselect_detectors = "tagged"
        if postselect_observables is None:
            postselect_observables = "tagged"
        detectors = range(len(index.detector_records))
        self._selection_source = "explicit"
        if isinstance(postselect_detectors, str):
            self._selection_source = postselect_detectors
            if postselect_detectors == "tagged":
                postselect_detectors = index.tagged_detectors
            elif postselect_detectors == "all":
                postselect_detectors = detectors
            elif postselect_detectors in index.detector_groups:
                self._selection_source = "group"
                postselect_detectors = index.detector_groups[postselect_detectors]
            else:
                raise ValueError("postselect_detectors must be 'tagged', 'all', a detector group or detector indices")
        self._detectors = validate_indices("postselect_detectors", postselect_detectors, detectors)
        self._observable_source: Literal["tagged", "explicit"] = "explicit"
        if isinstance(postselect_observables, str):
            if postselect_observables != "tagged":
                raise ValueError("postselect_observables must be 'tagged' or observable indices")
            self._observable_source = "tagged"
            postselect_observables = index.tagged_observables
        self._observables = validate_indices(
            "postselect_observables", postselect_observables, index.observable_records
        )
        if target_observables is None:
            target_observables = sorted(index.observable_records)
        self._targets = validate_indices(
            "target_observables", target_observables, index.observable_records
        )
        self._failure_mode = observable_failure_mode
        self._visible = index.available_records(
            available_measurements=available_measurements,
            available_records=available_records,
            delivery_measurements=self._delivery_measurements,
        )
        self._stages, self._visible = resolve_stages(
            index, stages, visible=self._visible, delivery=delivery, observables=self._observables,
        )
        if self._stages:
            self._selection_source = "stages"
            self._detectors = tuple(d for stage in self._stages for d in stage.postselect_detectors)
        self._audit = index._audit_for_records(
            detector_indices=self._detectors, observable_indices=self._observables,
            available_records=self._visible,
        )

    @classmethod
    def from_stim(cls, source: stim.Circuit | str | Path, **settings) -> Evaluation:
        """Compatibility spelling of Evaluation(source, **settings).

        Strings name files. Wrap in-memory Stim text in stim.Circuit(text).
        """
        return cls(source, **settings)

    @property
    def evaluation_mode(self) -> _EvaluationMode:
        """Acceptance requirement used by default for this task."""
        return self._declared_mode if self._declared_mode is not None else "diagnostic"

    @property
    def decoder(self) -> DecoderConfig | None:
        """A copy of the default recovery configuration for this task."""
        return deepcopy(self._decoder)

    def _resolve_decoder(self, decoder: str | DecoderConfig | None | EllipsisType) -> DecoderConfig | None:
        """Only an omitted argument inherits recovery. None requests raw flips."""
        if decoder is ...:
            return self.decoder
        return None if decoder is None else DecoderConfig._from_value(decoder)

    @property
    def required_fault_distance(self) -> int | None:
        """Explicit minimum for the silent flip test, if supplied."""
        return self._required_fault_distance

    @property
    def logical_intent(self) -> LogicalIntent | None:
        """The optional handoff declaration for planning and evaluating fidelity."""
        return self._logical_intent

    @property
    def circuit(self) -> stim.Circuit:
        """Return a copy for visualization or other Stim tools."""
        return self._circuit.copy()

    def inspect(self) -> RecordIndex:
        """Return the absolute measurement indices behind each parity."""
        return replace(self._index, observable_records=self._index.observable_records.copy())

    @property
    def available_detector_indices(self) -> tuple[int, ...]:
        """Detector columns computable from records available at the live boundary.

        Pass these IDs to ComplementaryGap to restrict the input of a live
        decision while retaining all columns for final recovery.
        """
        if self._visible is None:
            raise ValueError("Detector availability requires TICK[live-boundary], available_measurements, "
                             "available_records or a delivery_tick")
        return tuple(
            i for i, records in enumerate(self._index.detector_records)
            if all(m in self._visible for m in records)
        )

    def estimate_resources(
        self, *, until: str | int = "end",
        active_qubits: int | Sequence[int] | None = None,
        acceptance_rate: float | None = None,
        stage_acceptance: Sequence[tuple[int, float]] | None = None,
        result: EvaluationResult | None = None,
        stop_on_rejection: Literal["end", "immediate"] = "end",
    ) -> ResourceEstimate:
        """Estimate time and space-time volume without sampling.

        Each TICK closes a moment, including idle waits. A final physical
        layer without a trailing TICK also costs one tick. An explicit
        TICK[live-boundary] can end the accounting before diagnostic readout.

        Select a unique TICK tag, its zero-based index, or "delivery" to use
        the declared logical handoff. Supply occupied qubit counts (including
        idle allocations) as a constant or one value per counted moment.
        Without these counts the qubit-time volume is unknown.

        Use acceptance_rate for selection after a full run. For early stops,
        supply (cumulative ticks, conditional pass probability) pairs through
        the last counted moment. A rejection restarts the whole attempt.
        The caller defines success, e.g. a retained shot or a live delivery.
        Missing or zero success probability leaves per_output undefined.

        Pass result=task.run(...) for a live task to use measured acceptance,
        including deliveries left unscored by recovery. By default every
        attempt pays for the full path through the cutoff. For a single
        decision, a shorter path must reach the declared logical delivery
        or, absent that, the live marker. A list of visible records alone
        does not locate the decision in time.

        With explicit stages, "immediate" stops at each rejected stage
        with no additional delay. The sampler always runs the whole circuit.
        """
        delivery = self._logical_intent.delivery_tick if self._logical_intent else None
        if until == "delivery":
            if delivery is None:
                raise ValueError("The delivery cutoff requires a declared logical delivery tick")
            until = self._index.resolve_boundary(delivery).tick
        if stop_on_rejection not in ("end", "immediate"):
            raise ValueError("stop_on_rejection must be 'end' or 'immediate'")
        if stop_on_rejection == "immediate" and (result is None or not self._stages):
            raise ValueError("Immediate stops require a staged live result")
        if result is not None:
            if acceptance_rate is not None or stage_acceptance is not None:
                raise ValueError("Specify either a result or manual acceptance rates")
            rates = self._result_rates(result)
            if until != "end":
                cutoff = self._index.resolve_boundary(LIVE_BOUNDARY_TAG if until == "live_boundary" else until)
                if self._stages and cutoff.tick < self._stages[-1].boundary.tick:
                    raise ValueError("Resource cutoff precedes the last decision")
                if delivery is not None and cutoff.tick < self._index.resolve_boundary(delivery).tick:
                    raise ValueError("Resource cutoff precedes logical delivery")
                if not self._stages and delivery is None:
                    if self._index.live_boundary is None:
                        raise ValueError(
                            "A live result needs a decision tick, live boundary or logical delivery "
                            "for a prefix estimate. Use until='end' or supply manual rates."
                        )
                    if cutoff.tick < self._index.resolve_boundary(LIVE_BOUNDARY_TAG).tick:
                        raise ValueError("Resource cutoff precedes the live boundary")
            if stop_on_rejection == "end":
                acceptance_rate = result.metrics.acceptance_rate
            else:
                stage_acceptance = rates
        return estimate_resources(
            self._circuit, until=until, active_qubits=active_qubits,
            acceptance_rate=acceptance_rate,
            stage_acceptance=stage_acceptance, include_tail=result is not None,
        )

    def _result_rates(self, result: EvaluationResult) -> list[tuple[int, float]]:
        v = result.verification
        if self._declared_mode == "diagnostic" or v.evaluation_mode != "live":
            raise ValueError("Expected a live result")
        # Check the actual policy and record restrictions without rebuilding a DEM
        # or rerunning the sampler. Final recovery cannot alter live acceptance.
        audit = self.verify_causality(soft_postselection=v.soft_postselection)
        if (v.source_sha256 != self._sha256 or v.stages != self._stages
                or len(result.stages) != len(self._stages)
                or v.postselect_detectors != self._detectors or v.postselect_observables != self._observables
                or v.target_observables != self._targets or v.observable_failure_mode != self._failure_mode
                or v.available_records != audit.available_records or v.available_measurements != audit.available_measurements
                or v.delivery_tick != audit.delivery_tick or audit.status != "ok"):
            raise ValueError("Result and evaluation settings do not match")
        if not self._stages:
            return []
        return measured_rates(self._stages, result.stages, result.metrics)

    def audit_acceptance(self) -> AcceptanceAudit:
        """Check raw filters at the final decision only.

        Use verify_causality() for individual stage deadlines and gap inputs.
        """
        return self._audit

    def verify_causality(self, *, soft_postselection: GapRejection | None = None) -> CausalityReport:
        """Trace hard selection and gap inputs to absolute measurement records.

        A delivery tick caps the usable prefix. Without other restrictions we
        assume earlier records are available. This checks data dependencies,
        not device latency, survival of the output or feasibility of a retry.
        The logical label of a gap is a model hypothesis, not an observed bit.
        """
        gap_inputs = None
        if soft_postselection is not None:
            # An overridden compile() could read columns outside the declared subset.
            if type(soft_postselection) is not GapRejection or type(soft_postselection.gap) is not ComplementaryGap:
                raise TypeError("soft_postselection requires the built-in GapRejection and ComplementaryGap")
            gap = soft_postselection.gap
            if gap.observable not in self._index.observable_records:
                raise ValueError(f"Undeclared gap observable L{gap.observable}")
            ids = gap.detector_indices
            gap_inputs = self._index._audit_for_records(
                detector_indices=range(len(self._index.detector_records)) if ids is None else ids,
                observable_indices=(), available_records=self._visible,
            )
        return CausalityReport(
            direct_postselection=self._audit, gap_inputs=gap_inputs,
            live_boundary=self._index.live_boundary,
            delivery_tick=self._logical_intent.delivery_tick if self._logical_intent else None,
            delivery_measurements=self._delivery_measurements,
            available_measurements=len(self._visible) if isinstance(self._visible, range) else None,
            available_records=tuple(sorted(self._visible)) if isinstance(self._visible, frozenset) else None,
            stages=self._stages,
        )

    def verify(
        self, *, evaluation_mode: Literal["diagnostic", "live"] | None = None,
        soft_postselection: GapRejection | None = None,
    ) -> VerificationReport:
        """Check deterministic ideal annotations and postselection inputs.

        run() performs this check automatically. It concerns the supplied
        Stim operations, including any Clifford proxies. It does not certify a
        physical T state, the intended logical sign, completeness or distance.
        Stim raises ValueError for a nondeterministic detector or observable.
        A deterministic reference parity may be either zero or one.
        Diagnostic mode warns about late postselection inputs. Live mode
        requires a known boundary and rejects late inputs. Both modes allow
        terminal records for final recovery. A gap uses all detectors unless
        the request specifies a subset. Only detector inputs are audited for
        the gap because the logical label is a hypothesis in the model.
        Restricting columns leaves the target and its readout noise in the
        model. Physical decision latency requires separate measurements.
        """
        _validate_mode(evaluation_mode)
        if evaluation_mode is None:
            evaluation_mode = self.evaluation_mode
        elif self._declared_mode is not None and evaluation_mode != self._declared_mode:
            raise ValueError(
                f"evaluation_mode={evaluation_mode!r} conflicts with the task's "
                f"evaluation_mode={self._declared_mode!r}"
            )
        causality = self.verify_causality(soft_postselection=soft_postselection)
        audit, gap_inputs = causality.direct_postselection, causality.gap_inputs
        for stage in causality.stages:
            if stage.status != "violation":
                continue
            if stage.after_delivery:
                problem = "decision after logical delivery"
            elif stage.after_live_boundary:
                problem = "decision after the live boundary"
            else:
                problem = f"{stage.direct_postselection.violations[0]} before it is available"
            message = f"Decision stage {stage.decision_tick!r}: {problem}"
            if evaluation_mode == "live":
                raise ValueError(message)
            warnings.warn(message, UserWarning, stacklevel=2)
        visibility = (f"available_measurements={causality.available_measurements}"
                      if causality.available_records is None else
                      f"available_records={short_repr(causality.available_records)}")
        if evaluation_mode == "live":
            if audit.status == "unknown":
                raise ValueError(
                    "Live postselection requires TICK[live-boundary], available_measurements, "
                    "available_records or a delivery_tick"
                )
            if audit.violations:
                raise ValueError(
                    f"Live postselection on {audit.violations[0]} "
                    f"before it is available ({visibility})."
                )
        if gap_inputs is not None and gap_inputs.violations:
            message = (
                f"Gap rejection uses a late detector. {gap_inputs.violations[0]} "
                f"before it is available ({visibility}). "
                "Specify only available detector_indices for live postselection."
            )
            if evaluation_mode == "live":
                raise ValueError(message)
            warnings.warn(message, UserWarning, stacklevel=2)
        self._circuit.without_noise().detector_error_model(allow_gauge_detectors=False)
        _, references = self._circuit.reference_detector_and_observable_signs()
        tagged = self._index.tagged_detectors
        tagged_obs = self._index.tagged_observables
        overrides_det = bool(tagged) and set(tagged) != set(self._detectors)
        overrides_obs = bool(tagged_obs) and set(tagged_obs) != set(self._observables)
        if overrides_det:
            warnings.warn(
                f"Detector selection ({self._selection_source}) overrides circuit tags. "
                f"Tagged IDs {short_repr(tagged)}, selected IDs {short_repr(self._detectors)}.",
                UserWarning, stacklevel=2,
            )
        if overrides_obs:
            warnings.warn(
                "Observable selection overrides circuit tags. "
                f"Tagged IDs {short_repr(tagged_obs)}, selected IDs {short_repr(self._observables)}.",
                UserWarning, stacklevel=2,
            )
        overlap = sorted(set(self._targets).intersection(self._observables))
        if overlap:
            warnings.warn(
                f"Raw postselection also filters target observables {short_repr(overlap)}. "
                "Shots with raw flips on these targets are discarded before recovery.",
                UserWarning, stacklevel=2,
            )
        if audit.violations:
            warnings.warn(
                f"Hard postselection on {audit.violations[0]} "
                f"before it is available ({visibility}). "
                "The retention rate does not establish live acceptance.",
                UserWarning, stacklevel=2,
            )
        return VerificationReport(
            source_sha256=self._sha256, stim_version=stim.__version__,
            num_measurements=self._index.num_measurements,
            num_detectors=len(self._index.detector_records),
            observable_references={i: bool(references[i]) for i in self._index.observable_records},
            tagged_detectors=tagged, postselect_source=self._selection_source,
            tagged_observables=tagged_obs, observable_postselect_source=self._observable_source,
            overrides_tags=overrides_det or overrides_obs, live_boundary=self._index.live_boundary,
            postselect_detectors=self._detectors, postselect_observables=self._observables,
            target_observables=self._targets, observable_failure_mode=self._failure_mode,
            available_measurements=causality.available_measurements, direct_postselection=audit,
            available_records=causality.available_records, delivery_tick=causality.delivery_tick,
            delivery_measurements=causality.delivery_measurements,
            soft_postselection=deepcopy(soft_postselection), gap_inputs=gap_inputs,
            evaluation_mode=evaluation_mode, stages=self._stages,
            declared_logical_intent=self._logical_intent.to_dict() if self._logical_intent else None,
        )

    def verify_fault_tolerance(
        self, *, max_order: int, decoder: str | DecoderConfig | None | EllipsisType = ...,
        backend: FaultBackend = "auto",
        soft_postselection: GapRejection | None = None,
        max_configurations: int = 5_000_000, witness_limit: int = 8,
    ) -> FaultToleranceReport:
        """Check for accepted logical errors under this fixed hard selection and recovery.

        Uses the same target, reference, acceptance deadline and final decoder
        inputs as run(). Verify the task's acceptance requirement before
        enumeration. A pass applies only to the declared terminal test
        through the enumerated orders. Gap selection and decoder discards
        cannot currently certify this condition.

        Omit decoder to use the task's recovery or pass None for raw flips.
        The default uses Clifford signatures for this Stim input. To
        cross-check a small supported circuit, select backend="born".
        For physical Clifford+T text use a standalone FaultEnumerator.
        """
        verification = self.verify(soft_postselection=soft_postselection)
        decoder = self._resolve_decoder(decoder)
        return check_faults(
            self._circuit, index=self._index, verification=verification, decoder=decoder, backend=backend,
            source_sha256=self._sha256, targets=self._targets, failure_mode=self._failure_mode,
            max_order=max_order, max_configurations=max_configurations, witness_limit=witness_limit,
        )

    def fault_distance(
        self, *, max_order: int, backend: FaultBackend = "auto",
        max_configurations: int = 5_000_000, witness_limit: int = 8,
    ) -> FaultToleranceReport:
        """Bound the minimum order of a silent raw logical flip.

        Uses all declared detectors and this task's protected OBS predicate.
        Each independent physical location costs one. The acceptance policy
        and decoder are irrelevant to this diagnostic distance.
        To check a required distance D, searching through D - 1 suffices.
        Only a witness establishes a finite exact distance.
        The default uses Clifford signatures. The optional Born backend
        checks the same deterministic Stim parities on small circuits.
        """
        return check_faults(
            self._circuit, index=self._index, verification=None, decoder=None, backend=backend,
            required_fault_distance=self.required_fault_distance,
            source_sha256=self._sha256, targets=self._targets, failure_mode=self._failure_mode,
            max_order=max_order, max_configurations=max_configurations, witness_limit=witness_limit,
        )

    def verify_completeness(self) -> CompletenessReport:
        """Check all DET and OBS against fixed-input, noiseless Stim flows.

        Independent of postselection and target selection. Non-deterministic
        annotations raise ValueError. Uncovered parities are reported without
        assigning them to detectors or logical observables.
        """
        return check_completeness(self._circuit, self._index)

    def verify_classification(self, experiment: MemoryExperiment | QECExperiment) -> ClassificationReport:
        """Compare annotation roles with a trusted, rebuildable experiment.

        Detectors must lie in the reference detector space. Each observable
        must carry a nonzero logical class modulo that space. Check coverage
        separately, allowing redundant rows, basis changes and renumbering.
        The experiment must rebuild an unmodified tracker-generated builder
        buffer. It may filter annotations on a separate returned copy.
        Shared tracker errors and the caller's intended logical targets
        cannot be inferred from this comparison.
        """
        return check_classification(self._circuit, self._index, experiment)

    def compare_spaces(self, other: Evaluation | stim.Circuit | str | Path) -> EquivalenceReport:
        """Compare two annotation sets without assuming either is a trusted reference.

        Require matching ideal operations and deterministic annotations. Compare
        detector spaces and joint detector/observable spans in both directions.
        Equivalent spans can have different logical IDs and decoding behavior.
        """
        if not isinstance(other, Evaluation):
            other = Evaluation(other)
        return compare_spaces(self._circuit, self._index, other._circuit, other._index)

    def _sample_raw(
        self, shots: int, sampler: SamplerBackend, seed: int, batch_size: int,
        soft_postselection: GapRejection | None, *, select_batch=apply_post_selection,
    ) -> EvaluationMetrics:
        """Score reference-relative flips using identity recovery."""
        accepted = errors = 0
        soft_filter = soft_postselection.compile(self._circuit) if soft_postselection is not None else None
        with compile_sampler(self._circuit, backend=sampler, seed=seed) as sample:
            for start in range(0, shots, batch_size):
                det, obs = sample(min(batch_size, shots - start))
                _, kept = select_batch(
                    det, obs, list(self._detectors), list(self._observables), soft_filter=soft_filter,
                )
                # Apply the pipeline's target predicate with a zero prediction.
                count, failed = count_decoded_batch(
                    obs_filtered=kept,
                    result=DecodeResult(np.zeros_like(kept)),
                    post_select_corrected_observable_indices=None,
                    target_observable_indices=list(self._targets),
                    observable_failure_mode=self._failure_mode,
                )
                accepted += count
                errors += failed
        return EvaluationMetrics(shots, accepted, errors)

    def run(
        self, *, shots: int, sampler: SamplerBackend = DEFAULT_SAMPLER,
        decoder: str | DecoderConfig | None | EllipsisType = ...,
        seed: int = 0, batch_size: int = 10_000,
        evaluation_mode: Literal["diagnostic", "live"] | None = None,
        soft_postselection: GapRejection | None = None,
    ) -> EvaluationResult:
        """Verify and run a fixed number of attempts with one worker.

        The result contains verification, metrics and optional stage counts.
        Set evaluation_mode on the task. A conflicting per-call mode raises.
        Omit decoder to inherit recovery, pass a name or DecoderConfig to
        override it once, or pass None to count raw flips. Gap rejection
        uses its own solver on hard survivors, even with recovery disabled.
        The circuit snapshot, including any noise injected at construction, is used unchanged.
        In live mode the acceptance decision uses only records available
        at the boundary. The decoder still sees the full syndrome for
        recovery. Its discard policy can reduce scored but never accepted.
        """
        if any(type(v) is not int or v < 1 for v in (shots, batch_size)):
            raise ValueError("shots and batch_size must be positive integers")
        if type(seed) is not int or not 0 <= seed < 2**64:
            raise ValueError("seed must be an unsigned 64-bit integer")
        if not self._targets:
            raise ValueError(
                "Evaluation.run() requires at least one target observable. "
                "For a retained state without readout use verify_logical_intent(context, intent)."
            )
        verification = self.verify(evaluation_mode=evaluation_mode, soft_postselection=soft_postselection)
        policy = verification.soft_postselection
        decoder = self._resolve_decoder(decoder)
        counter = StageCounter(self._stages) if self._stages else None
        select_batch = counter.select if counter else apply_post_selection
        if decoder is None:
            metrics = self._sample_raw(shots, sampler, seed, batch_size, policy, select_batch=select_batch)
        else:
            pipeline = SimulationPipeline(
                max_shots=shots, max_errors=shots, batch_size=batch_size, num_workers=1, seed=seed,
                target_observable_indices=list(self._targets), observable_failure_mode=self._failure_mode,
                sampler_backend=sampler, decoder_config=decoder, print_progress=False,
                post_select_detector_indices=list(self._detectors),
                post_select_observable_indices=list(self._observables),
                soft_postselection=policy,
            )
            stats = (pipeline._run(self._circuit, select_batch=select_batch)
                     if counter else pipeline.run(self._circuit))
            scored = stats.post_selected_shots
            accepted = scored
            if verification.evaluation_mode == "live":
                if stats.pre_decode_shots is None:
                    raise RuntimeError("Live acceptance requires a pre-decode count")
                accepted = stats.pre_decode_shots
                if accepted > scored:
                    warnings.warn(
                        f"Decoder discarded {accepted - scored} of {accepted} live accepted shots. "
                        f"The logical error rate covers only the {scored} scored shots.",
                        UserWarning, stacklevel=2,
                    )
            metrics = EvaluationMetrics(stats.shots, accepted, stats.errors, unscored=accepted - scored)
        rows = counter.counts() if counter else ()
        return EvaluationResult(verification, sampler, decoder, seed, batch_size, metrics, rows)
