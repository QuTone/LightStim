import copy
import logging
import stim
import numpy as np
from typing import List, Dict, Any, Optional, Union, Literal, Set, Tuple, Sequence
from dataclasses import dataclass
from itertools import groupby

_log = logging.getLogger(__name__)

from ..ir import LIVE_BOUNDARY_TAG
from .._postselection_tags import postselect_detector_tag
from ._physical_unitary import check_noiseless_tags, clifft_lines, phase_positions, physical_block
from ._recording import _Journal, _record
from .trace import AtomicOperationTrace
from ..ir.tracker import POST_SELECT_TAG, SyndromeTracker, _append_detector
from ..ir.tracker_readout import _contains_parity, _insert_parity, _parity_mask
from ..noise.config import NoiseConfig
from ..noise.injector import NoiseInjector


def _boundary_tag(tag: str) -> str:
    if not isinstance(tag, str) or not tag.strip():
        raise ValueError("A boundary tag must be a nonempty string")
    if tag in ("SE_start", "noiseless"):
        raise ValueError(f"TICK[{tag}] is reserved for noise injection")
    if tag in ("end", "live_boundary", "delivery") or "=" in tag:
        raise ValueError(f"TICK[{tag}] conflicts with a resource or decision selector")
    return tag


def _tick_tags(circuit):
    for op in circuit:
        if isinstance(op, stim.CircuitRepeatBlock):
            yield from _tick_tags(op.body_copy())
        elif op.name == "TICK" and op.tag:
            yield op.tag


def _round_labels(value, rounds, validate, name):
    if value is None or isinstance(value, str):
        return validate(value) if value is not None else None
    if not isinstance(value, Sequence) or len(value) != rounds:
        raise ValueError(f"{name} requires one name per round")
    labels = tuple(validate(v) if v is not None else None for v in value)
    return labels if any(labels) else None


def _label_extraction(body, ticks_per_round, end_tags, groups):
    """Decorate the committed rounds, leaving tracker trials and compression untouched.

    The builder emits one extra leading TICK for each round after the first.
    Equal labels in a compressed run share a single copy of its Stim body.
    """
    stride = ticks_per_round + 1

    def labels(i):
        leading = end_tags[i - 1] if i and isinstance(end_tags, tuple) else None
        return leading, groups[i] if isinstance(groups, tuple) else groups

    def decorate(op, tag):
        if not tag or tag == op.tag:
            return op
        if op.tag and not (op.name == "DETECTOR" and op.tag == POST_SELECT_TAG):
            raise ValueError(f"Cannot replace {op.name}[{op.tag}] with {op.name}[{tag}]")
        return stim.CircuitInstruction(op.name, op.targets_copy(), op.gate_args_copy(), tag=tag)

    result = stim.Circuit()
    ticks = 0
    for op in body:
        if isinstance(op, stim.CircuitRepeatBlock):
            unit = op.body_copy()
            start = (ticks + 1) // stride
            if ((ticks + 1) % stride or unit.num_ticks != stride or unit[0].name != "TICK"
                    or any(isinstance(x, stim.CircuitRepeatBlock) for x in unit)):
                raise ValueError("Round tagging requires a REPEAT of complete extraction rounds")
            if isinstance(end_tags, tuple) or isinstance(groups, tuple):
                runs = ((key, sum(1 for _ in items)) for key, items in
                        groupby(map(labels, range(start, start + op.repeat_count))))
            else:
                runs = [(labels(start), op.repeat_count)]
            for (boundary, group), count in runs:
                tagged = stim.Circuit()
                tagged.append(decorate(unit[0], boundary))
                for inst in unit[1:]:
                    tagged.append(decorate(inst, group) if inst.name == "DETECTOR" else inst)
                result.append(stim.CircuitRepeatBlock(count, tagged, tag=op.tag))
            ticks += stride * op.repeat_count
        else:
            if op.name == "TICK":
                ticks += 1
                if ticks % stride == 0:
                    op = decorate(op, labels(ticks // stride)[0])
            elif op.name == "DETECTOR":
                op = decorate(op, labels(ticks // stride)[1])
            result.append(op)
    return result


def _make_noiseless(circuit: stim.Circuit) -> stim.Circuit:
    """Return a copy of circuit with all gate instructions tagged 'noiseless'.

    Structural instructions (TICK, SHIFT_COORDS, DETECTOR, etc.) are preserved
    as-is so that detector generation and time-shift logic are unaffected.
    """
    structural = {'TICK', 'SHIFT_COORDS', 'QUBIT_COORDS', 'DETECTOR', 'OBSERVABLE_INCLUDE'}
    result = stim.Circuit()
    for inst in circuit:
        if isinstance(inst, stim.CircuitRepeatBlock):
            result.append(stim.CircuitRepeatBlock(inst.repeat_count, _make_noiseless(inst.body_copy())))
        elif inst.name in structural:
            args = inst.gate_args_copy() or None
            result.append(inst.name, inst.targets_copy(), args, tag=inst.tag)
        else:
            args = inst.gate_args_copy() or None
            result.append(inst.name, inst.targets_copy(), args, tag="noiseless")
    return result


@dataclass(frozen=True)
class _MeasurementBlockAnalysis:
    circuit: stim.Circuit
    forward_symplectic_matrix: np.ndarray
    back_propagated_paulis: np.ndarray
    reset_paulis: Optional[np.ndarray]
    measurement_qubit_indices: List[int]
    measurement_bases: List[str]
    measurement_coords: list
    discarded_measurement_qubit_indices: Set[int]
    no_detector_mask: Optional[np.ndarray]


@dataclass(frozen=True)
class DataReadoutStage:
    """An explicit protocol boundary within one physical readout moment.

    ``qubits`` selects part of the caller's complete measurement dictionary.
    Couplers listed here are deactivated before tracking this stage; no gates,
    measurements, or TICKs are added by the stage boundary itself.
    """

    qubits: Tuple[int, ...]
    deactivate_couplers: Tuple[str, ...] = ()


class CircuitBuilder:
    """
    Constructs the Stim circuit for QEC experiments.
    SyndromeTracker automatically generates detectors and logical observables.
    NoiseInjector automatically injects noise to appropriate places according to the given noise model.
    """

    def __init__(self,
                 tracker: SyndromeTracker,
                 system_config: Any,
                 if_detector: bool = True):
        """
        Args:
            tracker: Initialized SyndromeTracker instance.
            system_config: Object containing system specs:
                           - qubit_coords: Dict[int, List[float]] OR List[List[float]]
                           - data_indices: List[int]
                           - syndrome_indices: List[int]
                           - syndrome_coords: List[List[float]]
        """
        self.tracker = tracker
        self.system = system_config
        self._circuit = stim.Circuit()
        self._phase_proxies: dict[int, stim.CircuitInstruction] = {}
        self.if_detector = if_detector
        self._journal = _Journal(self)
        self._pending_boundary = None
        # Deformation can release data from the live registry. Preserve their
        # earlier data role for post-hoc noise injection on the circuit prefix.
        self._retired_data_qubit_indices: Set[int] = set()
        # State set by apply_syndrome_extraction(z_only=True) for use by apply_data_readout
        self._z_only_syn_qubit_indices = None
        self._z_only_no_detector_mask  = None
        self._z_only_n_meas_per_round  = None

    @property
    def circuit(self) -> stim.Circuit:
        """Mutable Stim buffer. External writes need separate ownership checks."""
        self._journal.exposed = True
        return self._circuit

    @circuit.setter
    def circuit(self, value: stim.Circuit) -> None:
        self._journal.exposed = True
        self._circuit = value

    def _atomic_operation(self, kind):
        """Group the direct physical writes of an internal code-specific block."""
        return self._journal.operation(self, kind)

    @property
    def atomic_operations(self) -> AtomicOperationTrace:
        """Snapshot committed atomic operations and their noiseless Stim targets."""
        return AtomicOperationTrace(self._circuit, self._journal)

    def append_logical_history_observables(self, *, independent_only: bool = False) -> List[int]:
        """Export history without changing the existing observable selection."""
        return self.tracker.append_logical_history_observables(
            self._circuit, independent_only=independent_only
        )

    def _finalize_logical_history(self, circuit: stim.Circuit) -> stim.Circuit:
        """Finalize this complete circuit without replacing the build buffer.

        Independent output copies share the captured history but must not
        consume one another's observable IDs. The exporter reuses allocated
        history IDs and replaces its ID mapping on update, so a shallow copy
        isolates both that mapping and the allocator from the build buffer.
        """
        if self.if_detector and self.tracker is not None:
            tracker = self.tracker if circuit is self._circuit else copy.copy(self.tracker)
            tracker.append_logical_history_observables(circuit)
        return circuit

    # --------------------------------------------------------------------------
    # A. Setup & Initialization
    # --------------------------------------------------------------------------
    def write_coordinates(self, start_index: int = 0):
        """
        Generates QUBIT_COORDS instructions based on the system's layout.
        Essential for visualization.
        When start_index > 0, only writes coords for qubit indices >= start_index (for define-by-run).
        Tracks written indices to avoid duplicates from sequential coupler cycles.
        """
        if not hasattr(self, '_written_coord_indices'):
            self._written_coord_indices = set()

        coords_iterable = None
        if isinstance(self.system.qubit_coords, dict):
            coords_iterable = self.system.qubit_coords.items()
        elif isinstance(self.system.qubit_coords, list):
            coords_iterable = enumerate(self.system.qubit_coords)

        if coords_iterable:
            for q_index, coords in coords_iterable:
                if q_index >= start_index and q_index not in self._written_coord_indices:
                    self._circuit.append("QUBIT_COORDS", [q_index], list(coords))
                    self._written_coord_indices.add(q_index)

    def append_coordinates_for_new_qubits(self, start_index: int):
        """
        Insert QUBIT_COORDS for qubits with index >= start_index right after existing
        coords at the front of the circuit (instead of appending at the end).
        Used automatically by add_patch when builder is registered (define-by-run).
        """
        # Build circuit containing only the new QUBIT_COORDS
        new_coords_circuit = stim.Circuit()
        coords_iterable = None
        if isinstance(self.system.qubit_coords, dict):
            coords_iterable = self.system.qubit_coords.items()
        elif isinstance(self.system.qubit_coords, list):
            coords_iterable = enumerate(self.system.qubit_coords)
        if coords_iterable:
            for q_index, coords in coords_iterable:
                if q_index >= start_index:
                    new_coords_circuit.append("QUBIT_COORDS", [q_index], list(coords))
        # Insert at position start_index (first n_old instructions are existing coords)
        if start_index < self._journal.offset:
            self._journal.offset += len(new_coords_circuit)
        if self._phase_proxies:
            self._phase_proxies = {
                (i + len(new_coords_circuit) if i >= start_index else i): op
                for i, op in self._phase_proxies.items()
            }
        self._circuit = self._circuit[:start_index] + new_coords_circuit + self._circuit[start_index:]

    def initialize(self, init_dict: Dict[int, str], n: int, noiseless: bool = False):
        """
        Resets specific qubits in a given basis.

        Args:
            init_dict: Mapping from qubit index to basis ('X', 'Y', 'Z').
            n: Total number of qubits in the system.
            noiseless: If True, tag all reset instructions with 'noiseless' so that
                the noise injector skips them (useful for injection-phase init).
        """
        qubit_indices_x = [q for q, b in init_dict.items() if b == 'X']
        qubit_indices_y = [q for q, b in init_dict.items() if b == 'Y']
        qubit_indices_z = [q for q, b in init_dict.items() if b == 'Z']

        resets = stim.Circuit()
        tag = "noiseless" if noiseless else ""
        # Match destructive readout's X, Y, Z grouping in both the circuit
        # and the preparation tableau.
        if qubit_indices_x:
            resets.append("RX", qubit_indices_x, tag=tag)
        if qubit_indices_y:
            resets.append("RY", qubit_indices_y, tag=tag)
        if qubit_indices_z:
            resets.append("R", qubit_indices_z, tag=tag)

        with self._journal.operation(self, "initialize", body=resets, noiseless=bool(noiseless)):
            self._circuit += resets
            init_tableau = self._get_initialization_tableau(
                qubit_indices_x=qubit_indices_x,
                qubit_indices_y=qubit_indices_y,
                qubit_indices_z=qubit_indices_z,
                n=n,
            )

            # Auxiliary preparation does not introduce a protected logical input.
            # Its known constraint must retain its stabilizer role even before it
            # has a measurement record (notably lattice-surgery bridge data).
            stabilizer_qubits = set(getattr(self.system, "syndrome_indices", ()))
            for name, patch in getattr(self.system, "coupler_patches", {}).items():
                if patch.num_logicals == 0:
                    mapping = self.system.local_to_global_map[name]
                    stabilizer_qubits.update(mapping[q] for q in patch.data_indices)
            self.tracker.process_initialization(
                init_tableau, stabilizer_qubits=stabilizer_qubits,
            )

            # Track active qubits (logical lifetime)
            self.system.active_qubit_indices.update(init_dict.keys())

    def stabilizer_canonicalization(self, stabilizer_uids: Optional[Set[int]] = None) -> None:
        """
        Re-organize stabilizer tableau into stabilizers vs logicals using
        the code-defined canonical basis.

        This can be used after encoding or to finalize a composite SE round
        whose explicit measurement blocks were processed separately.
        """
        self.tracker.stabilizer_canonicalization(self.system, stabilizer_uids)

    def logical_canonicalization(self, canonical_logicals: Dict[int, "np.ndarray"]) -> None:
        """
        Replace logical operators with preferred canonical representatives.
        Call after stabilizer_canonicalization(), before SE.

        Args:
            canonical_logicals: {logical_index: pauli_vector (2n,)}
        """
        self.tracker.logical_canonicalization(canonical_logicals)

    # --------------------------------------------------------------------------
    # B. Syndrome Extraction
    # --------------------------------------------------------------------------
    def apply_syndrome_extraction(self,
                                  circuit_chunk: stim.Circuit,
                                  rounds: int = 1,
                                  noiseless: bool = False,
                                  z_only: bool = False,
                                  measurement_blocks: Optional[Tuple[stim.Circuit, ...]] = None,
                                  *,
                                  end_tag: Optional[Union[str, Sequence[Optional[str]]]] = None,
                                  postselect_group: Optional[Union[str, Sequence[Optional[str]]]] = None):
        """
        Applies syndrome extraction with automated Tracker integration.

        Args:
            circuit_chunk: A Stim circuit representing ONE round of stabilizer measurement.
                           Only includes circuit operations. The last instruction has to be syndrome qubit measurement.
            rounds: Number of times to repeat.
            noiseless: If True, tag all gate instructions in circuit_chunk as 'noiseless'
                so the noise injector skips them. Useful for injection-stabilization rounds.
            z_only: If True, only Z-ancilla measurements emit DETECTOR instructions.
                X-ancilla are still measured (so the tableau update is correct) but
                suppressed from the DEM. State is stored for apply_data_readout(z_only=True).
            end_tag: Name the existing TICK after the final round, or provide
                one name per round. The next readout or unitary supplies the
                final separator. A missing separator is an error at export.
            postselect_group: Mark all detectors emitted here with one
                postselection group or provide a name per round. In either
                sequence, None leaves a round unchanged.
        """
        # ONE engine: every round goes through the measurement-block path
        # (the engine on main).  A call without explicit blocks treats the
        # whole chunk as a single block; the legacy single-block engine is
        # gone (review: do not maintain two syndrome-extraction engines).
        if rounds < 1:
            if end_tag is not None or postselect_group is not None:
                raise ValueError("Round annotations require at least one extraction round")
            return
        self._check_boundary_resolved()
        if z_only and self.if_detector and getattr(self.system, "active_gauges", ()):
            raise ValueError("z_only readout is not supported for subsystem gauges; use the full detector pipeline.")

        blocks = tuple(measurement_blocks or (circuit_chunk,))
        if not blocks:
            raise ValueError("measurement_blocks must not be empty.")
        if noiseless:
            for block in blocks:
                check_noiseless_tags(block)
            blocks = tuple(_make_noiseless(block) for block in blocks)

        end_tags = _round_labels(end_tag, rounds, _boundary_tag, "end_tag")
        groups = _round_labels(postselect_group, rounds, postselect_detector_tag, "postselect_group")
        final_tag = end_tags[-1] if isinstance(end_tags, tuple) else end_tags
        if end_tags is not None:
            names = [v for v in end_tags if v] if isinstance(end_tags, tuple) else [end_tags]
            occupied = set(_tick_tags(self._circuit))
            for block in blocks:
                occupied.update(_tick_tags(block))
            if len(names) != len(set(names)) or occupied.intersection(names):
                raise ValueError("Each end_tag must identify a unique TICK")
        if not self.if_detector and groups is not None:
            raise ValueError("postselect_group requires detector generation")
        ticks = sum(block.num_ticks for block in blocks)
        params = dict(rounds=rounds, noiseless=bool(noiseless), z_only=bool(z_only))
        if not self.if_detector:
            # Use the actual emitted block as the delta. Stim may fuse its
            # first instruction with the previous extraction or reset layer.
            body = self._join_measurement_blocks(blocks)
            if rounds > 1:
                steady_round_body = stim.Circuit()
                steady_round_body.append("TICK")
                steady_round_body += body
                body += steady_round_body
                if rounds > 2:
                    body.append(stim.CircuitRepeatBlock(rounds - 2, steady_round_body))
            if isinstance(end_tags, tuple):
                body = _label_extraction(body, ticks, end_tags, groups)
            with self._journal.operation(self, "syndrome_extraction", body=body, **params):
                self._circuit += body
        else:
            with self._journal.operation(self, "syndrome_extraction", **params):
                start = len(self._circuit)
                self._apply_syndrome_extraction_blocks(blocks, rounds, z_only)
                if groups is not None or isinstance(end_tags, tuple):
                    tagged = _label_extraction(self._circuit[start:], ticks, end_tags, groups)
                    self._circuit = self._circuit[:start] + tagged
        if final_tag and len(self._circuit) and self._circuit[-1].name == "TICK":
            self.mark_boundary(final_tag)
        elif final_tag:
            # The following layer owns this separator. Inserting a TICK
            # here could change idle noise or separate shared operations.
            self._pending_boundary = (len(self._circuit), final_tag)

    def _apply_syndrome_extraction_blocks(
        self, blocks: Tuple[stim.Circuit, ...], rounds: int, z_only: bool,
    ):
        """Track and emit one or more rounds of prepared measurement blocks."""
        analyses = tuple(
            self._analyze_measurement_block(block, z_only=z_only)
            for block in blocks
        )
        if z_only:
            if len(analyses) != 1:
                raise ValueError(
                    "z_only readout currently supports one measurement block per SE round."
                )
            analysis = analyses[0]
            self._z_only_syn_qubit_indices = (
                analysis.measurement_qubit_indices
            )
            self._z_only_no_detector_mask = analysis.no_detector_mask
            self._z_only_n_meas_per_round = len(
                analysis.measurement_qubit_indices
            )

        _log.debug("Applying first round of syndrome extraction...")
        self._process_measurement_blocks(
            output_circuit=self._circuit,
            analyses=analyses,
            shift_round=True,
        )

        if rounds <= 1:
            return

        _log.debug("Applying second syndrome-extraction round...")
        first_round_logical_components = set(
            self.tracker.stabilizer_with_logical_components
        )
        # A selected product can close against a detector from an earlier
        # round. Give the tracker the prefix before compressing equal bodies.
        steady_start = len(self._circuit)
        self._circuit.append("TICK")
        self._process_measurement_blocks(
            output_circuit=self._circuit,
            analyses=analyses,
            shift_round=True,
        )
        if self.tracker.logical_tracking != "slabs":
            self.tracker.stabilizer_with_logical_components.update(
                first_round_logical_components
            )

        if rounds <= 2:
            return

        repeated_round_body = self._try_compress_steady_rounds(
            repetitions=rounds - 2,
            analyses=analyses,
        )
        if repeated_round_body is not None:
            self._circuit.append(stim.CircuitRepeatBlock(
                rounds - 2,
                repeated_round_body,
            ))
            return

        if (self.tracker.logical_tracking == "slabs"
                or getattr(self.system, "active_gauges", ())
                or not self._uses_disposable_syndrome_readout(analyses)):
            # Subsystem rounds must preserve classification at every physical
            # boundary even when the verified periodic compression declines.
            # The legacy disposable fallback reuses a body without verifying it.
            persistent_logical_components = set(
                self.tracker.stabilizer_with_logical_components
            )
            explicit_start = len(self._circuit)
            first_body = None
            can_repeat = not getattr(self.system, "active_gauges", ())
            for _ in range(rounds - 2):
                start = len(self._circuit)
                self._circuit.append("TICK")
                self._process_measurement_blocks(
                    output_circuit=self._circuit,
                    analyses=analyses,
                    shift_round=True,
                )
                if can_repeat:
                    body = self._circuit[start:]
                    if first_body is None:
                        first_body = body
                    elif body != first_body:
                        can_repeat = False
                if self.tracker.logical_tracking != "slabs":
                    self.tracker.stabilizer_with_logical_components.update(
                        persistent_logical_components
                    )
                    persistent_logical_components.update(
                        self.tracker.stabilizer_with_logical_components
                    )
            # All state updates above really occurred. Compact only byte-equal
            # emitted bodies; this does not extrapolate an unverified tracker
            # transition or omit accumulated logical-frame records.
            if can_repeat:
                self._circuit = self._circuit[:explicit_start]
                self._circuit.append(stim.CircuitRepeatBlock(rounds - 2, first_body))
            return

        self._circuit.append(stim.CircuitRepeatBlock(
            rounds - 2,
            self._circuit[steady_start:],
        ))

        persistent_logical_components = set(
            self.tracker.stabilizer_with_logical_components
        )
        for _ in range(rounds - 2):
            promotable_stabilizer_rows = []
            for analysis in analyses:
                repeated_base_idx = self.tracker.total_measurements
                self.tracker.meas_rec_to_idx_map.update({
                    repeated_base_idx + i: qubit
                    for i, qubit in enumerate(
                        analysis.measurement_qubit_indices
                    )
                })
                promotable_stabilizer_rows.append(
                    self.tracker.process_mid_measurement(
                        circuit=stim.Circuit(),
                        circuit_chunk=analysis.circuit,
                        forward_symplectic_matrix=(
                            analysis.forward_symplectic_matrix
                        ),
                        back_propagated_paulis=(
                            analysis.back_propagated_paulis
                        ),
                        reset_paulis=analysis.reset_paulis,
                        measurement_qubit_indices=(
                            analysis.measurement_qubit_indices
                        ),
                        measurement_bases=analysis.measurement_bases,
                        measurement_coords=analysis.measurement_coords,
                        discarded_measurement_qubit_indices=(
                            analysis.discarded_measurement_qubit_indices
                        ),
                        no_detector_mask=np.ones(
                            len(analysis.measurement_qubit_indices),
                            dtype=bool,
                        ),
                    )
                )
            self._finish_measurement_block_group(
                analyses,
                promotable_stabilizer_rows=tuple(
                    promotable_stabilizer_rows
                ),
            )
            self.tracker.stabilizer_with_logical_components.update(
                persistent_logical_components
            )
            persistent_logical_components.update(
                self.tracker.stabilizer_with_logical_components
            )

    @staticmethod
    def _join_measurement_blocks(
        measurement_blocks: Tuple[stim.Circuit, ...],
    ) -> stim.Circuit:
        circuit = stim.Circuit()
        for block in measurement_blocks:
            circuit += block
        return circuit

    @staticmethod
    def _uses_disposable_syndrome_readout(
        analyses: Tuple[_MeasurementBlockAnalysis, ...],
    ) -> bool:
        return all(
            analysis.discarded_measurement_qubit_indices
            == set(analysis.measurement_qubit_indices)
            for analysis in analyses
        )

    def _analyze_measurement_block(
        self,
        circuit: stim.Circuit,
        *,
        z_only: bool,
    ) -> _MeasurementBlockAnalysis:
        tableau = stim.Tableau.from_circuit(
            circuit, ignore_noise=True, ignore_measurement=True, ignore_reset=True)
        (
            back_propagated_paulis,
            measurement_qubit_indices,
            measurement_bases,
        ) = self._get_back_propagated_pauli(
            circuit,
            self.tracker.num_qubits,
            include_measurement_bases=True,
            tableau=tableau,
        )
        if circuit.num_measurements != len(measurement_qubit_indices):
            raise ValueError(
                "Each syndrome measurement block must contain exactly one "
                "terminal readout layer. Declare multiple measurement_blocks "
                "instead of placing an earlier measurement inside one block."
            )

        reset_paulis = self._get_terminal_reset_paulis(
            circuit,
            self.tracker.num_qubits,
            measurement_qubit_indices,
        )
        forward_symplectic_matrix = self.tracker.get_forward_symplectic_matrix(
            circuit,
            self.tracker.num_qubits,
            tableau=tableau,
        )
        measurement_coords = [
            self.system.qubit_coords[i]
            for i in measurement_qubit_indices
        ]
        patch_syndrome_qubits = set(self.system.active_syndrome_indices)
        discarded_measurement_qubit_indices = (
            set(measurement_qubit_indices) & patch_syndrome_qubits
        )
        if discarded_measurement_qubit_indices and (
            discarded_measurement_qubit_indices
            != set(measurement_qubit_indices)
        ):
            raise ValueError(
                "A measurement block cannot currently mix disposable syndrome "
                "ancillas with retained data-qubit measurements."
            )

        no_detector_mask = None
        if z_only:
            x_ancillas = set(self.system.active_syndrome_indices_x)
            no_detector_mask = np.array(
                [q in x_ancillas for q in measurement_qubit_indices],
                dtype=bool,
            )

        return _MeasurementBlockAnalysis(
            circuit=circuit,
            forward_symplectic_matrix=forward_symplectic_matrix,
            back_propagated_paulis=back_propagated_paulis,
            reset_paulis=reset_paulis,
            measurement_qubit_indices=measurement_qubit_indices,
            measurement_bases=measurement_bases,
            measurement_coords=measurement_coords,
            discarded_measurement_qubit_indices=(
                discarded_measurement_qubit_indices
            ),
            no_detector_mask=no_detector_mask,
        )

    def _try_canonicalize_stateful_code_frame(
        self,
        analysis: _MeasurementBlockAnalysis,
        *,
        tracker: Optional[SyndromeTracker] = None,
    ) -> bool:
        """Find and classify a code frame inside a retained-data block."""
        tracker = self.tracker if tracker is None else tracker
        # Resetting retained data can temporarily leave no protected logical
        # rows. Frame discovery still has to recover the declared code's k,
        # rather than accept that temporary tracked rank as its target.
        required_logicals = (
            tracker._declared_num_logicals
            if tracker.logical_tracking == "slabs"
            else tracker.expected_num_logicals
        )
        if (
            required_logicals == 0
            or tracker.logicals.count == required_logicals
        ):
            return False

        prefix = stim.Circuit()
        saw_unitary = False
        unitary_instruction_count = 0
        checked_instruction_count = 0

        for instruction in analysis.circuit:
            if not isinstance(instruction, stim.CircuitInstruction):
                continue
            gate = stim.gate_data(instruction.name)
            if gate.is_unitary:
                prefix.append(
                    instruction.name,
                    instruction.targets_copy(),
                    instruction.gate_args_copy(),
                )
                saw_unitary = True
                unitary_instruction_count += 1
                continue
            if instruction.name != "TICK" or not saw_unitary:
                continue
            if unitary_instruction_count == checked_instruction_count:
                continue
            checked_instruction_count = unitary_instruction_count

            probe = copy.deepcopy(tracker)
            probe.process_unitary_block(prefix)
            try:
                probe.rebase_stabilizers_onto_code_basis(self.system)
            except RuntimeError:
                continue
            if probe.logicals.count != required_logicals:
                continue

            tracker.process_unitary_block(prefix)
            tracker.rebase_stabilizers_onto_code_basis(self.system)
            tracker.process_unitary_block(prefix.inverse())
            return True

        return False

    def _process_measurement_blocks(
        self,
        *,
        output_circuit: stim.Circuit,
        analyses: Tuple[_MeasurementBlockAnalysis, ...],
        shift_round: bool,
        tracker: Optional[SyndromeTracker] = None,
    ) -> None:
        tracker = self.tracker if tracker is None else tracker
        subsystem = bool(getattr(self.system, "active_gauges", ()))
        if subsystem:
            tracker.classify_subsystem_state(self.system)
            self._classify_subsystem_roles(tracker)
        promotable_stabilizer_rows = []
        for block_index, analysis in enumerate(analyses):
            output_circuit += analysis.circuit
            measurement_base_idx = tracker.total_measurements
            tracker.meas_rec_to_idx_map.update({
                measurement_base_idx + i: qubit
                for i, qubit in enumerate(
                    analysis.measurement_qubit_indices
                )
            })
            if shift_round and block_index == 0:
                output_circuit.append("SHIFT_COORDS", [], [0, 0, 1])

            reset_paulis = analysis.reset_paulis
            if not analysis.discarded_measurement_qubit_indices:
                if reset_paulis is not None:
                    tracker.process_resets(reset_paulis)
                    reset_paulis = None
                if not subsystem:
                    self._try_canonicalize_stateful_code_frame(
                        analysis,
                        tracker=tracker,
                    )

            promotable_stabilizer_rows.append(
                tracker.process_mid_measurement(
                    circuit=output_circuit,
                    circuit_chunk=analysis.circuit,
                    forward_symplectic_matrix=(
                        analysis.forward_symplectic_matrix
                    ),
                    back_propagated_paulis=(
                        analysis.back_propagated_paulis
                    ),
                    reset_paulis=reset_paulis,
                    measurement_qubit_indices=(
                        analysis.measurement_qubit_indices
                    ),
                    measurement_bases=analysis.measurement_bases,
                    measurement_coords=analysis.measurement_coords,
                    discarded_measurement_qubit_indices=(
                        analysis.discarded_measurement_qubit_indices
                    ),
                    no_detector_mask=analysis.no_detector_mask,
                )
            )
            if subsystem:
                tracker.classify_subsystem_state(self.system)
                self._classify_subsystem_roles(tracker)
        self._finish_measurement_block_group(
            analyses,
            promotable_stabilizer_rows=tuple(
                promotable_stabilizer_rows
            ),
            tracker=tracker,
        )

    def _finish_measurement_block_group(
        self,
        analyses: Tuple[_MeasurementBlockAnalysis, ...],
        *,
        promotable_stabilizer_rows: Tuple[Set[int], ...],
        tracker: Optional[SyndromeTracker] = None,
    ) -> None:
        """Apply Builder-owned state classification at an SE-round boundary."""
        tracker = self.tracker if tracker is None else tracker
        if getattr(self.system, "active_gauges", ()):
            # Already classified from the physical state after every block.
            # The static centre is a code declaration, not a gauge-phase basis.
            return
        if self._uses_disposable_syndrome_readout(analyses):
            if len(analyses) == 1:
                tracker.promote_stabilizer_rows_to_logicals(
                    promotable_stabilizer_rows[0]
                )
            else:
                tracker.rebase_stabilizers_onto_code_basis(self.system)
            if tracker.logical_tracking == "slabs":
                tracker._v2_classify_stabilizers(self._active_role_space(tracker=tracker))
        else:
            tracker.validate_logical_count(
                context="syndrome-extraction round"
            )

    def _try_compress_steady_rounds(
        self,
        *,
        repetitions: int,
        analyses: Tuple[_MeasurementBlockAnalysis, ...],
    ) -> Optional[stim.Circuit]:
        """Compress a verified repeated SE state transition into one Stim body.

        The second round defines a candidate canonical logical representative.
        Two additional rounds are evaluated on a tracker copy. If stabilizer
        records remain fixed to an old measurement, adjacent-round detector
        products remove that anchor before the verified body is repeated.
        A naturally stable logical Pauli may accumulate a fixed parity of
        each round's records; these increments stay in the final live tracker.
        """
        tracker = self.tracker
        if (
            repetitions < 1
            or tracker.logicals.count != 1
            or tracker.expected_num_logicals != 1
            or tracker.stabilizer_with_logical_components
            or tracker._gauge_logical_vectors
            or tracker.logical_history
            or tracker.absorbed_ops.count
            or tracker.post_select_row_indices
            or self._circuit.num_observables > 0
            or tracker.total_observables > 0
        ):
            return None

        if any(
            record < 0
            for tableau in (tracker.stabilizers, tracker.logicals)
            for records in tableau.records
            for record in records
        ):
            return None

        canonical_logical = {0: tracker.logicals.matrix[0].copy()}
        baseline_logical_records = set(tracker.logicals.records[0])
        initial_total_measurements = tracker.total_measurements
        round_syn_qubits = [
            qubit
            for analysis in analyses
            for qubit in analysis.measurement_qubit_indices
        ]
        measurements_per_round = len(round_syn_qubits)
        probe = copy.deepcopy(tracker)
        probe_states = []
        probe_round_bodies = []
        probe_role_states = []
        probe_logical_paulis_stable = []
        previous_logical_records = baseline_logical_records

        try:
            for _ in range(2):
                probe_round_body = stim.Circuit()
                probe_round_body.append("TICK")
                self._process_measurement_blocks(
                    output_circuit=probe_round_body,
                    analyses=analyses,
                    shift_round=True,
                    tracker=probe,
                )
                # Compression advances the real tracker without visiting each
                # measurement. Historical parities need their absolute record
                # indices from those visits, so use the ordinary update path.
                if (probe.logical_history
                        or probe.post_select_row_indices
                        or probe._gauge_logical_vectors
                        or probe.logicals.count != 1
                        or probe.expected_num_logicals != 1
                        or probe._declared_num_logicals != tracker._declared_num_logicals):
                    return None
                probe_logical_paulis_stable.append(np.array_equal(
                    probe.logicals.matrix[0], canonical_logical[0]
                ))
                probe.logical_canonicalization(canonical_logical)
                if tracker.logical_tracking == "slabs":
                    # This memory-round compression only handles a stable bare
                    # code frame. New dressed/history directions need the full
                    # update path, even if detector bodies happen to match.
                    if probe._dressed_stabilizer_rows or probe.absorbed_ops.count:
                        return None
                    probe_role_states.append((
                        frozenset(probe._classified_stabilizer_rows),
                        frozenset(probe._dressed_stabilizer_rows),
                        None if probe._v2_role_space is None else probe._v2_role_space.copy(),
                        probe.absorbed_ops.matrix.copy(),
                    ))

                logical_records = set(probe.logicals.records[0])
                logical_delta = tuple(sorted(
                    record - probe.total_measurements
                    for record in previous_logical_records ^ logical_records
                ))
                stabilizer_record_offsets = tuple(
                    tuple(sorted(
                        record - probe.total_measurements
                        for record in records
                    ))
                    for records in probe.stabilizers.records
                )
                probe_states.append((
                    probe.stabilizers.matrix.copy(),
                    stabilizer_record_offsets,
                    logical_delta,
                ))
                probe_round_bodies.append(probe_round_body)
                previous_logical_records = logical_records
        except (RuntimeError, ValueError):
            return None

        first_matrix, first_stabilizer_offsets, first_logical_delta = probe_states[0]
        second_matrix, second_stabilizer_offsets, second_logical_delta = probe_states[1]
        if probe_role_states:
            first_roles, second_roles = probe_role_states
            if (first_roles[:2] != second_roles[:2]
                    or not np.array_equal(first_roles[2], second_roles[2])
                    or not np.array_equal(first_roles[3], second_roles[3])):
                return None
        if (
            not np.array_equal(first_matrix, second_matrix)
            or first_logical_delta != second_logical_delta
            or any(offset >= 0 for offset in first_logical_delta)
            or any(
                offset >= 0
                for records in first_stabilizer_offsets
                for offset in records
            )
        ):
            return None

        stable_round_body = (
            first_stabilizer_offsets == second_stabilizer_offsets
            and probe_round_bodies[0] == probe_round_bodies[1]
        )
        if first_logical_delta and (
            not stable_round_body or not all(probe_logical_paulis_stable)
        ):
            # Expanding support to nonzero record increments must preserve the
            # explicit path's exact detector/observable parities. An anchored
            # detector rewrite or a different logical representative can
            # instead change these parities by combinations of detectors.
            return None
        if stable_round_body:
            repeated_round_body = probe_round_bodies[0].copy()
        else:
            anchored_stabilizers = all(
                tuple(
                    offset - measurements_per_round
                    for offset in first_offsets
                )
                == second_offsets
                for first_offsets, second_offsets in zip(
                    first_stabilizer_offsets,
                    second_stabilizer_offsets,
                )
            )
            if not anchored_stabilizers:
                return None
            repeated_round_body = self._make_periodic_detector_body(
                previous_body=probe_round_bodies[0],
                current_body=probe_round_bodies[1],
                measurements_per_round=measurements_per_round,
            )
            if repeated_round_body is None:
                return None

        final_total_measurements = (
            initial_total_measurements
            + repetitions * measurements_per_round
        )
        final_stabilizer_records = [
            [final_total_measurements + offset for offset in offsets]
            for offsets in first_stabilizer_offsets
        ]
        if any(
            record < 0
            for records in final_stabilizer_records
            for record in records
        ):
            return None

        if any(offset < -measurements_per_round for offset in first_logical_delta):
            # Only translate increments from the current round. A transition
            # that also removes older logical records needs a more general
            # record recurrence than this shortcut supports.
            return None

        # A stable logical Pauli can acquire the same record parity each round.
        # Keep every translated increment in the live tracker: moving it into
        # an observable here would hide it from a later measurement or readout.
        final_logical_records = set(baseline_logical_records)
        if first_logical_delta:
            for round_index in range(1, repetitions + 1):
                round_end = (
                    initial_total_measurements
                    + round_index * measurements_per_round
                )
                final_logical_records.symmetric_difference_update(
                    round_end + offset for offset in first_logical_delta
                )

        tracker.stabilizers.matrix = first_matrix
        tracker._classified_stabilizer_rows = set(probe._classified_stabilizer_rows)
        tracker.stabilizers.records = final_stabilizer_records
        tracker.logicals.matrix = canonical_logical[0].reshape(1, -1)
        tracker.logicals.records = [sorted(final_logical_records)]
        tracker.total_measurements = final_total_measurements
        if tracker.logical_tracking == "slabs":
            tracker._dressed_stabilizer_rows = set(probe._dressed_stabilizer_rows)
            tracker.stabilizer_with_logical_components = set(probe.stabilizer_with_logical_components)
            tracker._v2_role_space = (None if probe._v2_role_space is None
                                      else probe._v2_role_space.copy())
            tracker.absorbed_ops = copy.deepcopy(probe.absorbed_ops)
            tracker._v2_sync_budget()

        for records in final_stabilizer_records:
            for record in records:
                position = (
                    record - final_total_measurements
                ) % measurements_per_round
                tracker.meas_rec_to_idx_map[record] = round_syn_qubits[position]
        for record in final_logical_records:
            if record >= initial_total_measurements:
                position = (record - initial_total_measurements) % measurements_per_round
                tracker.meas_rec_to_idx_map[record] = round_syn_qubits[position]

        _log.debug(
            "Compressed %d steady syndrome-extraction rounds with logical delta %s.",
            repetitions,
            first_logical_delta,
        )
        return repeated_round_body

    @staticmethod
    def _make_periodic_detector_body(
        *,
        previous_body: stim.Circuit,
        current_body: stim.Circuit,
        measurements_per_round: int,
    ) -> Optional[stim.Circuit]:
        """Eliminate fixed record anchors using adjacent-round detectors."""
        previous_instructions = list(previous_body)
        current_instructions = list(current_body)
        if len(previous_instructions) != len(current_instructions):
            return None

        result = stim.Circuit()
        for previous, current in zip(
            previous_instructions,
            current_instructions,
        ):
            if (
                not isinstance(previous, stim.CircuitInstruction)
                or not isinstance(current, stim.CircuitInstruction)
            ):
                return None
            if current.name != "DETECTOR":
                if previous != current:
                    return None
                result.append(
                    current.name,
                    current.targets_copy(),
                    current.gate_args_copy(),
                    tag=current.tag,
                )
                continue
            if (
                previous.name != "DETECTOR"
                or previous.gate_args_copy() != current.gate_args_copy()
                or previous.tag != current.tag
            ):
                return None

            record_offsets = set()
            for target in current.targets_copy():
                if not target.is_measurement_record_target:
                    return None
                record_offsets.symmetric_difference_update([target.value])
            for target in previous.targets_copy():
                if not target.is_measurement_record_target:
                    return None
                record_offsets.symmetric_difference_update([
                    target.value - measurements_per_round
                ])
            result.append(
                "DETECTOR",
                [
                    stim.target_rec(offset)
                    for offset in sorted(record_offsets)
                ],
                current.gate_args_copy(),
                tag=current.tag,
            )

        return result

    # --------------------------------------------------------------------------
    # C. Unitary Block (Logical Gates, Unitary Encoding, etc.)
    # --------------------------------------------------------------------------

    @staticmethod
    def _get_terminal_reset_paulis(
        circuit_chunk: stim.Circuit,
        num_qubits: int,
        measurement_qubit_indices: List[int],
    ) -> Optional[np.ndarray]:
        """Return input-reset stabilizers for the terminal readout targets."""
        reset_basis_by_qubit = {}
        reset_bases = {
            "R": "Z",
            "RZ": "Z",
            "RX": "X",
            "RY": "Y",
        }
        measured_qubits = set(measurement_qubit_indices)
        instructions = list(circuit_chunk)
        measurement_names = {"M", "MZ", "MR", "MRZ", "MX", "MRX"}
        measurement_positions = [
            k
            for k, instruction in enumerate(instructions)
            if (
                isinstance(instruction, stim.CircuitInstruction)
                and instruction.name in measurement_names
            )
        ]
        if not measurement_positions:
            return None
        terminal_measurement_position = min(measurement_positions)
        selected_instructions = instructions[:terminal_measurement_position]

        for instruction in selected_instructions:
            if not isinstance(instruction, stim.CircuitInstruction):
                continue
            basis = reset_bases.get(instruction.name)
            if basis is None:
                continue
            for target in instruction.targets_copy():
                if target.is_qubit_target and target.value in measured_qubits:
                    reset_basis_by_qubit[target.value] = basis

        missing = sorted(measured_qubits - reset_basis_by_qubit.keys())
        if len(missing) == len(measured_qubits):
            return None
        if missing:
            raise ValueError(
                "A measurement block must reset either every terminal target before "
                "the readout or none of them; partial reset coverage is not yet supported. "
                f"Missing resets for qubits {missing}."
            )

        reset_paulis = np.zeros(
            (len(measurement_qubit_indices), 2 * num_qubits),
            dtype=np.uint8,
        )
        for row_idx, qubit in enumerate(measurement_qubit_indices):
            basis = reset_basis_by_qubit[qubit]
            if basis in ("X", "Y"):
                reset_paulis[row_idx, qubit] = 1
            if basis in ("Z", "Y"):
                reset_paulis[row_idx, num_qubits + qubit] = 1

        return reset_paulis

    @staticmethod
    def _get_back_propagated_pauli(
        circuit_chunk: stim.Circuit,
        num_qubits: int,
        *,
        include_measurement_bases: bool = False,
        tableau: Optional[stim.Tableau] = None,
    ) -> Union[
        Tuple[np.ndarray, List[int]],
        Tuple[np.ndarray, List[int], List[str]],
    ]:
        """
        Back-propagate the terminal syndrome-readout layer through the circuit.

        The readout layer may contain several contiguous measurement
        instructions in X/Z bases. Rows are returned in Stim measurement
        record order, so a terminal ``M z0 z1; MX x0 x1`` produces the Z rows
        followed by the X rows.

        Terminal measurement targets, QEC-patch syndrome roles, and qubits
        explicitly reset by this block are distinct sets. Only Pauli factors
        fixed by an explicit reset in this physical block are removed from the
        returned input observables.

        The default two-item return preserves the existing helper contract.
        Builder internals request the optional measurement-basis list when
        constructing a physical measurement-block analysis.
        """
        measurement_basis_by_gate = {
            "M": "Z",
            "MZ": "Z",
            "MR": "Z",
            "MRZ": "Z",
            "MX": "X",
            "MRX": "X",
        }
        terminal_measurements = []
        for instruction in reversed(list(circuit_chunk)):
            if not isinstance(instruction, stim.CircuitInstruction):
                break
            basis = measurement_basis_by_gate.get(instruction.name)
            if basis is None:
                break
            terminal_measurements.append((instruction, basis))

        if not terminal_measurements:
            last_name = circuit_chunk[-1].name if len(circuit_chunk) else "<empty circuit>"
            raise ValueError(
                "The circuit chunk must end with an X/Z syndrome-qubit "
                f"measurement; got {last_name}."
            )
        terminal_measurements.reverse()

        # Step 1. Get the back-propagated Pauli string
        # Convert to tableau and get numpy representation (binary array in symplectic representation)
        # We ignore measurement/reset to treat the circuit as a unitary operation for analysis.
        se_tableau = tableau if tableau is not None else stim.Tableau.from_circuit(
            circuit_chunk, ignore_noise=True, ignore_measurement=True, ignore_reset=True)
        # Only unsigned Pauli support enters this tracker calculation. Stim's
        # signed inverse also reconstructs phases in cubic time; those phases
        # were discarded immediately by to_numpy below.
        se_tableau_inverse = se_tableau.inverse(unsigned=True)

        # 6 outputs: x2x, x2z, z2x, z2z, x_signs, z_signs
        x2x, x2z, z2x, z2z, _, _ = se_tableau_inverse.to_numpy()

        measurement_qubit_indices = []
        measurement_bases = []
        back_pauli_x_rows = []
        back_pauli_z_rows = []
        for instruction, basis in terminal_measurements:
            for target in instruction.targets_copy():
                if not target.is_qubit_target:
                    continue
                qubit = target.value
                measurement_qubit_indices.append(qubit)
                measurement_bases.append(basis)

                if basis == "X":
                    row_x = x2x[qubit]
                    row_z = x2z[qubit]
                else:
                    row_x = z2x[qubit]
                    row_z = z2z[qubit]

                back_pauli_x_rows.append(row_x)
                back_pauli_z_rows.append(row_z)

        back_pauli_x = np.asarray(back_pauli_x_rows, dtype=np.uint8)
        back_pauli_z = np.asarray(back_pauli_z_rows, dtype=np.uint8)

        reset_bits = {
            "R": (0, 1),
            "RZ": (0, 1),
            "RX": (1, 0),
            "RY": (1, 1),
        }
        reset_by_qubit = {}
        for instruction in circuit_chunk:
            if not isinstance(instruction, stim.CircuitInstruction):
                continue
            if instruction.name in measurement_basis_by_gate:
                break
            bits = reset_bits.get(instruction.name)
            if bits is None:
                continue
            for target in instruction.targets_copy():
                if target.is_qubit_target:
                    reset_by_qubit[target.value] = bits

        # A factor can be projected out only when this block physically resets
        # that qubit into the same Pauli eigenbasis. Merely being measured at the
        # terminal boundary, or carrying a syndrome role in QECPatch, is not
        # sufficient.
        removable_reset_qubits = sorted(reset_by_qubit)
        if removable_reset_qubits:
            reset_x = back_pauli_x[:, removable_reset_qubits]
            reset_z = back_pauli_z[:, removable_reset_qubits]
            expected = np.asarray([reset_by_qubit[q] for q in removable_reset_qubits],
                                  dtype=np.uint8)
            invalid = ((reset_x | reset_z).astype(bool)
                       & ((reset_x != expected[:, 0]) | (reset_z != expected[:, 1])))
            if invalid.any():
                # Row-major selection preserves the historical first error.
                row_idx, reset_idx = np.argwhere(invalid)[0]
                qubit = removable_reset_qubits[int(reset_idx)]
                actual = (int(reset_x[row_idx, reset_idx]), int(reset_z[row_idx, reset_idx]))
                raise ValueError(
                    "Back-propagated syndrome factor "
                    f"{actual} on qubit {qubit} is not stabilized by "
                    f"its reset basis {reset_by_qubit[qubit]}. The measurement is "
                    "not a deterministic syndrome or flag outcome."
                )

            back_pauli_x[:, removable_reset_qubits] = 0
            back_pauli_z[:, removable_reset_qubits] = 0

        # Padding the back-propagated Pauli string to the full size of the system
        current_size = back_pauli_x.shape[1]

        if current_size < num_qubits:
            pad_width = num_qubits - current_size
            # Pad indices: ((top, bottom), (left, right))
            # We only pad columns on the right with 0s (Identity)
            back_pauli_x = np.pad(back_pauli_x, ((0, 0), (0, pad_width)), mode='constant', constant_values=0)
            back_pauli_z = np.pad(back_pauli_z, ((0, 0), (0, pad_width)), mode='constant', constant_values=0)
        elif current_size > num_qubits:
            raise ValueError(f"Circuit chunk has qubit index {current_size-1} which exceeds system size {num_qubits}.")

        # stack x_part and z_part to get the full 2n-bitstring
        back_pauli = np.hstack([back_pauli_x, back_pauli_z])

        if include_measurement_bases:
            return (
                back_pauli,
                measurement_qubit_indices,
                measurement_bases,
            )
        return back_pauli, measurement_qubit_indices


    @_record
    def apply_unitary_block(self, unitary_block: stim.Circuit | str, noiseless: bool = False):
        """
        Applies a unitary circuit block and updates the tracker's tableau.

        This method is used for logical operations (e.g., transversal CNOT) that
        need to update the stabilizer tableau to reflect the unitary transformation.

        Args:
            unitary_block: A unitary Stim circuit or one instruction per line
                of physical text, e.g. ``"H 0\nT 0\nT_DAG 1"``. Text supports
                untagged Stim unitaries, TICK, T and T_DAG on quantum targets.
                T and T_DAG appear as tagged S and S_DAG in the Stim circuit
                and atomic trace. Use to_clifft_text() for the physical gates.
                Check detector validity separately on the physical protocol.
            noiseless: If True, tag all gate instructions with 'noiseless' so that
                       noise injection rules skip them. Incompatible with T tags.
        """
        physical = isinstance(unitary_block, str)
        if physical:
            unitary_block = physical_block(unitary_block, self.tracker.num_qubits)
        if noiseless:
            check_noiseless_tags(unitary_block)
        self._start_layer()
        if physical:
            self._phase_proxies.update(phase_positions(unitary_block, len(self._circuit)))

        if noiseless:
            # Re-emit each instruction with the noiseless tag
            for inst in unitary_block:
                if isinstance(inst, stim.CircuitInstruction):
                    self._circuit.append(
                        inst.name, inst.targets_copy(), inst.gate_args_copy(),
                        tag="noiseless",
                    )
        else:
            self._circuit += unitary_block

        # Update the tracker's tableau to reflect the unitary transformation
        self.tracker.process_unitary_block(unitary_block)

    # --------------------------------------------------------------------------
    # D. Logical Coupler Activity, Stabilizer Masking/Unmasking
    # --------------------------------------------------------------------------
    @_record
    def combine_patches(self, patch_names: List[str], output_patch, name: str):
        """Adopt established active checks as one patch, without physical gates.

        The local-index output template must already use global coordinates.
        Currently supports one code patch plus active zero-logical couplers,
        preserving the protected logical count. Returns a fresh global view;
        source views are retired. Validation failure leaves state unchanged.
        """
        from .patch_combination import combine_patches
        return combine_patches(self, patch_names, output_patch, name)

    @_record
    def activate_coupler(self, name: str):
        """
        Turn on the logical coupler. A wrapper for QECSystem.activate_coupler.
        This changes the active stabilizer set for the NEXT round of extraction.
        """
        # Call the system's state manager
        self.system.activate_coupler(name)

    @_record
    def deactivate_coupler(self, name: str):
        """
        Turn off the logical coupler and restore original patch boundaries.
        A wrapper for QECSystem.deactivate_coupler.
        """
        self.system.deactivate_coupler(name)

    def mask_stabilizers(self, ids: Set[int]):
        """
        Mask (Deactivate) the stabilizers with the given ids.
        To be implemented.
        """
        pass

    def unmask_stabilizers(self, ids: Set[int]):
        """
        Unmask (Activate) the stabilizers with the given ids.
        To be implemented.
        """
        pass


    # --------------------------------------------------------------------------
    # E. Data Qubit Measurement
    # --------------------------------------------------------------------------
    @_record
    def apply_mid_data_readout(
        self,
        measurements: Dict[int, str],
        *,
        noiseless: bool = False,
    ) -> None:
        """Measure retained data qubits without closing the experiment.

        Unlike :meth:`apply_data_readout`, this method updates the tracker and
        leaves all surviving state available for later syndrome-extraction
        rounds. The current measurement engine supports X- and Z-basis
        retained-data readout. Measured qubits leave the active lifetime, but
        stabilizer support is unchanged until the system geometry is updated.

        Args:
            measurements: Data-qubit index to measurement basis (``X`` or
                ``Z``).
            noiseless: Tag the physical measurements so noise injection skips
                them.
        """
        if not measurements:
            raise ValueError("measurements must not be empty.")

        normalized = {
            qubit: str(basis).upper()
            for qubit, basis in measurements.items()
        }
        bad_bases = sorted(set(normalized.values()) - {"X", "Z"})
        if bad_bases:
            raise ValueError(
                "Mid-circuit data readout supports only X and Z bases; got "
                f"{bad_bases}."
            )
        non_data = set(normalized) - set(self.system.data_indices)
        if non_data:
            raise ValueError(
                "Mid-circuit data readout requires registered data qubits; got "
                f"{sorted(non_data)}."
            )
        inactive = set(normalized) - set(self.system.active_qubit_indices)
        if inactive:
            raise ValueError(
                "Mid-circuit data readout requires active qubits; got inactive "
                f"indices {sorted(inactive)}."
            )

        self._start_layer()

        block = stim.Circuit()
        tag = "noiseless" if noiseless else ""
        x_qubits = sorted(
            qubit for qubit, basis in normalized.items() if basis == "X"
        )
        z_qubits = sorted(
            qubit for qubit, basis in normalized.items() if basis == "Z"
        )
        if x_qubits:
            block.append("MX", x_qubits, tag=tag)
        if z_qubits:
            block.append("M", z_qubits, tag=tag)

        if self.if_detector:
            analysis = self._analyze_measurement_block(block, z_only=False)
            if analysis.discarded_measurement_qubit_indices:
                raise ValueError(
                    "Mid-circuit data readout cannot discard syndrome ancillas."
                )
            self._process_measurement_blocks(
                output_circuit=self._circuit,
                analyses=(analysis,),
                shift_round=True,
            )
        else:
            self._circuit += block
            self._circuit.append("SHIFT_COORDS", [], [0, 0, 1])

        self.system.active_qubit_indices.difference_update(normalized)

    def _active_role_space(self, *, tracker=None) -> np.ndarray:
        """Declared stabilizer/gauge role space in the current physical frame."""
        from ..utils.tableau_utils import stabilizers_to_symplectic
        tracker = self.tracker if tracker is None else tracker
        return stabilizers_to_symplectic(
            self.system,
            list(self.system.active_stabilizers)
            + list(getattr(self.system, "active_gauges", ())),
            tracker.num_qubits,
        )

    def _classify_subsystem_roles(self, tracker) -> None:
        if tracker.logical_tracking != "slabs":
            return
        role_space = self._active_role_space(tracker=tracker)
        # The existing subsystem classifier distinguishes established gauge
        # rows from as-yet unclassified preparation constraints. Those input
        # constraints are still bare; absence from G does not make them logical.
        preparation = [i for i in range(tracker.stabilizers.count)
                       if i not in tracker._classified_stabilizer_rows]
        if preparation:
            role_space = np.vstack((role_space, tracker.stabilizers.matrix[preparation]))
        tracker._v2_classify_stabilizers(role_space)

    def _data_readout_context(self, measured_qubits) -> dict:
        if self.tracker.logical_tracking != "slabs":
            return {}
        from ..utils.linear_algebra import kernel_gf2
        from ..utils.subsystem_algebra import independent_row_indices
        from ..utils.pauli_backend import multiply_binary
        n = self.tracker.num_qubits
        declared = self._active_role_space()
        continuing = set(self.system.active_qubit_indices) - set(measured_qubits)
        retired = sorted(set(range(n)) - continuing)
        columns = retired + [n + q for q in retired]
        combinations = kernel_gf2(declared[:, columns].T)
        active = multiply_binary(combinations, declared)
        active = active[independent_row_indices(active)]
        return {"active_stabilizers": active}

    def _check_boundary_resolved(self):
        if self._pending_boundary is not None:
            offset, tag = self._pending_boundary
            if len(self._circuit) == offset + 1 and self._circuit[-1].name == "TICK":
                self.mark_boundary(tag)
                return
            raise ValueError(f"end_tag={tag!r} requires a following TICK separator")

    def _start_layer(self, *, live_boundary=False):
        tag = LIVE_BOUNDARY_TAG if live_boundary else ""
        if self._pending_boundary is not None:
            offset, pending = self._pending_boundary
            if tag and pending != tag:
                raise ValueError(f"Cannot mark TICK[{pending}] as a live boundary")
            if len(self._circuit) != offset:
                self._check_boundary_resolved()
            tag = pending
        if len(self._circuit) and self._circuit[-1].name != "TICK":
            if tag and tag in _tick_tags(self._circuit):
                raise ValueError(f"Duplicate boundary TICK[{tag}]")
            self._circuit.append("TICK", tag=tag)
        elif tag:
            self.mark_boundary(tag)
        self._pending_boundary = None

    def mark_boundary(self, tag: str) -> None:
        """Name an existing trailing TICK without adding an idle layer.

        A name identifies one boundary. Calling again at the same TICK
        with the same name is safe. Existing tags are never overwritten.
        """
        tag = _boundary_tag(tag)
        if len(self._circuit) == 0 or self._circuit[-1].name != "TICK":
            raise ValueError("A boundary requires an existing trailing TICK")
        if self._pending_boundary not in (None, (len(self._circuit) - 1, tag)):
            raise ValueError("Conflicting TICK for the pending extraction boundary")
        tick = self._circuit[-1]
        if tick.tag and tick.tag != tag:
            raise ValueError(f"Cannot replace TICK[{tick.tag}] with TICK[{tag}]")
        if tag in _tick_tags(self._circuit[:-1]):
            raise ValueError(f"Duplicate boundary TICK[{tag}]")
        if not tick.tag:
            self._circuit.pop()
            self._circuit.append("TICK", tag=tag)
            self._journal.retag_boundary(self._circuit)
        self._pending_boundary = None

    def mark_live_boundary(self) -> None:
        """Equivalent to mark_boundary("live-boundary")."""
        self.mark_boundary(LIVE_BOUNDARY_TAG)

    def _append_data_readout_layer(self, final_measurements, *, noiseless=False, live_boundary=False):
        """Emit the original one-call XYZ layer and return its physical order."""
        self._start_layer(live_boundary=live_boundary)
        n = self.tracker.num_qubits
        sorted_indices = []
        tag = "noiseless" if noiseless else ""
        for basis, gate in (("X", "MX"), ("Y", "MY"), ("Z", "M")):
            indices = [q for q, b in final_measurements.items() if b == basis]
            if indices:
                self._circuit.append(gate, indices, tag=tag)
            sorted_indices.extend(indices)
        final_paulis = np.zeros((len(sorted_indices), 2*n), dtype=np.uint8)
        for i, q in enumerate(sorted_indices):
            basis = final_measurements[q]
            if basis in ("X", "Y"):
                final_paulis[i, q] = 1
            if basis in ("Y", "Z"):
                final_paulis[i, n+q] = 1
        return sorted_indices, final_paulis

    def apply_staged_data_readout(
        self,
        final_measurements: Dict[int, str],
        stages: Sequence[DataReadoutStage],
        *,
        noiseless: bool = False,
    ) -> None:
        """Track explicit protocol stages without splitting the physical layer.

        The full measurement dictionary determines the unchanged physical XYZ
        order. Stages only partition its qubits for state updates, including
        declared coupler deactivations. Absolute record indices connect these
        two orders; no patch/corridor ownership is inferred here.
        """
        stages = tuple(stages)
        staged_qubits = [q for stage in stages for q in stage.qubits]
        if (len(staged_qubits) != len(set(staged_qubits))
                or set(staged_qubits) != set(final_measurements)):
            raise ValueError("Readout stages must partition the measurement qubits exactly once")
        if any(basis not in ("X", "Y", "Z") for basis in final_measurements.values()):
            raise ValueError("Readout bases must be X, Y, or Z")
        for stage in stages:
            for name in stage.deactivate_couplers:
                if name not in self.system.coupler_patches:
                    raise ValueError(f"Unknown readout-stage coupler {name!r}")

        with self._journal.staged():
            # Explicit historical control keeps its original single-call tracker.
            # The physical layer is identical to the staged default in both paths.
            if self.tracker.logical_tracking == "legacy":
                self.apply_data_readout(final_measurements, noiseless=noiseless)
                for stage in stages:
                    for name in stage.deactivate_couplers:
                        self.deactivate_coupler(name)
                return

            if self.if_detector and getattr(self.system, "active_gauges", ()):
                self.tracker.classify_subsystem_state(self.system, require_complete=True)
                self._classify_subsystem_roles(self.tracker)
            self._journal.drain(self._circuit)
            sorted_indices, final_paulis = self._append_data_readout_layer(
                final_measurements, noiseless=noiseless)
            # The physical XYZ order and semantic stage order can be different.
            owners = {}
            self._journal.drain(self._circuit, owners)
            positions = {q: i for i, q in enumerate(sorted_indices)}
            base = self.tracker.total_measurements
            if self.if_detector:
                self.tracker.total_measurements += len(sorted_indices)
                self.tracker.meas_rec_to_idx_map.update(
                    {base+i: q for i, q in enumerate(sorted_indices)})
            for stage in stages:
                for name in stage.deactivate_couplers:
                    self.deactivate_coupler(name)
                selected = sorted(positions[q] for q in stage.qubits)
                if selected:
                    with self._journal.operation(self, "staged_data_readout", noiseless=noiseless):
                        if self.if_detector:
                            self.tracker.process_data_measurement(
                                circuit=self._circuit,
                                final_paulis=final_paulis[selected],
                                idx_to_coord_map=self.system.qubit_coords,
                                syndrome_qubit_indices=self.system.syndrome_indices,
                                measurement_record_indices=[base+i for i in selected],
                                **self._data_readout_context(stage.qubits),
                            )
                    # A failed stage cannot claim an ID later reused by another action.
                    owners.update(dict.fromkeys(stage.qubits, len(self._journal.events) - 1))
                elif self.if_detector and stage.deactivate_couplers:
                    # A zero-data coupler can still declare a code boundary.
                    self.tracker._v2_classify_stabilizers(
                        self._data_readout_context(())["active_stabilizers"])
                self.system.active_qubit_indices.difference_update(stage.qubits)

    @_record
    def apply_data_readout(self, final_measurements: Dict[int, str] = None, noiseless: bool = False,
                           z_only: bool = False, resolve_absorbed: bool = True, *,
                           live_boundary: bool = False):
        """
        Applies destructive measurement on data qubits and calls Tracker to
        resolve remaining stabilizers into Detectors/Observables.

        Args:
            final_measurements: Dict mapping qubit index to measurement basis ('X', 'Y', 'Z').
            noiseless: If True, tag measurement instructions with 'noiseless' so that
                       noise injection rules skip them.
            z_only: If True, use the manual Z checks and the tracker's observables.
                Requires apply_syndrome_extraction to have been called with z_only=True.
            live_boundary: Tag the readout separator as TICK[live-boundary].
                This does not add a layer or select detectors for postselection.
        """
        if final_measurements is None:
            final_measurements = {q: 'Z' for q in self.system.data_indices}
        if self.if_detector and z_only and self._z_only_syn_qubit_indices is None:
            raise ValueError(
                "z_only readout requires a current target-code SE round. "
                "After measurement-only shrink, use the default tracker readout "
                "or first apply target SE with z_only=True."
            )
        if self.if_detector and getattr(self.system, "active_gauges", ()):
            if z_only:
                raise ValueError("z_only readout is not supported for subsystem gauges; use the full detector pipeline.")
            self.tracker.classify_subsystem_state(self.system, require_complete=True)
            self._classify_subsystem_roles(self.tracker)

        sorted_indices, final_paulis = self._append_data_readout_layer(
            final_measurements, noiseless=noiseless, live_boundary=live_boundary)

        if self.if_detector:
            readout_context = self._data_readout_context(sorted_indices)
            if z_only:
                syn_qubit_indices = self._z_only_syn_qubit_indices
                no_detector_mask  = self._z_only_no_detector_mask
                n_meas_per_round  = self._z_only_n_meas_per_round
                x_anc_set = {q for q, masked in zip(syn_qubit_indices, no_detector_mask) if masked}

                data_indices = sorted_indices  # already M'd above in Z basis
                data_pos     = {q: i for i, q in enumerate(data_indices)}
                n_data       = len(data_indices)
                z_anc_pos    = {q: i for i, q in enumerate(syn_qubit_indices) if q not in x_anc_set}

                z_start = len(self._circuit)
                for stab in self.system.active_stabilizers_z:
                    recs = [stim.target_rec(-n_data + data_pos[q]) for q in stab['data_indices']]
                    recs.append(stim.target_rec(-n_data - n_meas_per_round + z_anc_pos[stab['syn_idx']]))
                    self._circuit.append("DETECTOR", recs)

                # Retain the manual Z basis and the tracker's logical roles.
                n_before = len(self._circuit)
                self.tracker.process_data_measurement(
                    circuit=self._circuit,
                    final_paulis=final_paulis,
                    idx_to_coord_map=self.system.qubit_coords,
                    syndrome_qubit_indices=self.system.syndrome_indices,
                    resolve_absorbed=resolve_absorbed,
                    **readout_context,
                )
                annotations = self._circuit[n_before:]
                self._circuit = self._circuit[:n_before]
                selected = [op for op in annotations
                            if op.name == "DETECTOR" and op.tag == POST_SELECT_TAG]
                if selected:
                    # All final checks share the same record cursor. Transfer
                    # tags by parity, independent of the order of rec targets.
                    def mask(op):
                        return _parity_mask(-t.value - 1 for t in op.targets_copy())

                    remaining = {mask(op): op for op in selected}
                    z_checks = self._circuit[z_start:]
                    self._circuit = self._circuit[:z_start]
                    basis = {}
                    for op in z_checks:
                        parity = mask(op)
                        _insert_parity(basis, parity)
                        _append_detector(self._circuit, op.targets_copy(), [],
                                         post_select=remaining.pop(parity, None) is not None)
                    # A selected product must stay intact, even if the manual
                    # basis contains only its individual factors.
                    for parity, op in remaining.items():
                        if _contains_parity(basis, parity):
                            self._circuit.append(op)
                for op in annotations:
                    if op.name == "OBSERVABLE_INCLUDE":
                        self._circuit.append(op)
            else:
                self.tracker.process_data_measurement(
                    circuit=self._circuit,
                    final_paulis=final_paulis,
                    idx_to_coord_map=self.system.qubit_coords,
                    syndrome_qubit_indices=self.system.syndrome_indices,
                    resolve_absorbed=resolve_absorbed,
                    **readout_context,
                )

        # Remove measured qubits from active set (ready for reuse)
        self.system.active_qubit_indices.difference_update(final_measurements.keys())

    # --------------------------------------------------------------------------
    # F. Final Build & Noise Injection
    # --------------------------------------------------------------------------
    def build_noisy_circuit(
        self,
        noise_params: NoiseConfig,
        noise_model: str = 'circuit_level',
        *,
        circuit: Optional[stim.Circuit] = None,
    ) -> stim.Circuit:
        """
        Consumes the clean circuit and applies noise using the specified model strategy.

        Args:
            noise_params: Noise parameters (NoiseConfig).
            noise_model: The name of the factory method in NoiseInjector to use.
                         e.g., 'circuit_level' -> calls NoiseInjector.from_circuit_level(...)
                         e.g., 'circuit_level_with_idling' -> adds idle noise every moment
                         e.g., 'custom_test'   -> calls NoiseInjector.from_custom_test(...)
            circuit: Optional complete clean circuit with the same record
                stream as the tracker. Its historical targets are finalized
                before noise injection; the builder's buffer is not replaced.
        """
        self._check_boundary_resolved()
        # 1. Construct the expected factory method name
        method_name = f"from_{noise_model}"

        # 2. Dynamically retrieve the method from the NoiseInjector class
        if not hasattr(NoiseInjector, method_name):
            # Fallback or nice error message showing available options
            valid_methods = [m.replace("from_", "") for m in dir(NoiseInjector) if m.startswith("from_")]
            raise ValueError(f"Unknown noise model '{noise_model}'. "
                             f"Expected one of: {valid_methods}")

        factory_method = getattr(NoiseInjector, method_name)
        clean_circuit = self._finalize_logical_history(
            self._circuit if circuit is None else circuit,
        )

        # 3. Inject noise
        # Most models target data qubits for idle noise. The per-moment model
        # instead needs the complete physical-qubit universe so that it can
        # take the complement of each moment's operated qubits.
        current_data = {self.system.index_map[coord] for coord in self.system.data_coords}
        data_indices = sorted(current_data | self._retired_data_qubit_indices)
        target_indices = (
            list(range(clean_circuit.num_qubits))
            if noise_model == "circuit_level_with_idling"
            else data_indices
        )
        injector = factory_method(noise_params, target_indices)
        noisy_circuit = injector.inject_noise(clean_circuit)

        return noisy_circuit

    # --------------------------------------------------------------------------
    # G. Helpers
    # --------------------------------------------------------------------------
    @staticmethod
    def _get_initialization_tableau(qubit_indices_x: List[int], qubit_indices_y: List[int], qubit_indices_z: List[int], n: int):
        """
        Generates preparation rows in X, Y, Z order, matching the reset gates.
        Args:
            qubit_indices_x: List[int]
            qubit_indices_y: List[int]
            qubit_indices_z: List[int]
            n: int
        Returns:
            initialized_tableau: np.ndarray
        """
        # 1. X Basis: (X=1, Z=0)
        # Shape is (len, 2n). If len=0, it's safe.
        t_x = np.zeros((len(qubit_indices_x), 2 * n), dtype=int)
        if qubit_indices_x:
            t_x[np.arange(len(qubit_indices_x)), qubit_indices_x] = 1

        # 2. Y Basis: (X=1, Z=1)
        t_y = np.zeros((len(qubit_indices_y), 2 * n), dtype=int)
        if qubit_indices_y:
            # Set X part
            t_y[np.arange(len(qubit_indices_y)), qubit_indices_y] = 1
            # Set Z part (same row!)
            cols_z = [i + n for i in qubit_indices_y]
            t_y[np.arange(len(qubit_indices_y)), cols_z] = 1

        # 3. Z Basis: (X=0, Z=1)
        t_z = np.zeros((len(qubit_indices_z), 2 * n), dtype=int)
        if qubit_indices_z:
            cols = [i + n for i in qubit_indices_z]
            t_z[np.arange(len(qubit_indices_z)), cols] = 1

        # 4. Stack
        # Since all sub-matrices have 2*n columns, vstack works even if some have 0 rows.
        return np.vstack([t_x, t_y, t_z])


    def to_stim_circuit(self, *, include_logical_history: bool = True) -> stim.Circuit:
        """Return the finished circuit, including historical targets by default.

        Physical T and T_DAG gates use tagged Clifford proxies in this view.
        Call to_clifft_text() to execute those physical gates.

        ``circuit`` remains the mutable construction buffer. Call this method
        only after constructing the protocol; it appends new targets after the
        native readout observables, preserving their IDs. A false option leaves
        the current buffer unchanged (it does not retract earlier exports).
        """
        self._check_boundary_resolved()
        if self.if_detector and include_logical_history:
            self._finalize_logical_history(self._circuit)
        return self.circuit

    def to_clifft_text(self, *, include_logical_history: bool = True) -> str:
        """Export physical program text without importing Clifft.

        Restore T and T_DAG from physical unitary blocks. Keep the current
        measurements, detectors and observables, stripping Stim tags. Retain
        the Stim circuit for postselection tags and boundary names. Detector
        annotations from the tracker remain candidates until independently
        verified. Clifft checks backend gate support when compiling the text.
        """
        proxy = self.to_stim_circuit(include_logical_history=include_logical_history)
        return "\n".join(clifft_lines(proxy, self._phase_proxies))
