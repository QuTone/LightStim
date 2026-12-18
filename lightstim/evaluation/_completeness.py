"""Coverage of ideal, fixed-input measurement parities over GF(2)."""

from __future__ import annotations

from dataclasses import dataclass

import stim

from ._records import RecordIndex


_MAX_COLUMNS = 32_768
_MAX_WITNESS_TERMS = 2_000_000


@dataclass(frozen=True)
class ParityRelation:
    """XOR of the listed detector and observable supports is the zero vector."""

    detectors: tuple[int, ...]
    observables: tuple[int, ...]


@dataclass(frozen=True)
class MissingParity:
    """An uncovered XOR of absolute record IDs and its noiseless value."""

    measurements: tuple[int, ...]
    reference: bool


@dataclass(frozen=True)
class CompletenessReport:
    """Compare all declared parities with the circuit's fixed-input constraints.

    Counts use declared IDs, including zero rows. Dependencies within each
    family and relations spanning their intersection are reported separately.
    Observables in the detector span include zero rows. An intersection
    direction can also require several observables together.
    Each missing parity adds an independent direction to the declared span.
    Coverage says nothing about the intended roles of these directions.
    """

    num_measurements: int
    num_detectors: int
    num_observables: int
    detector_rank: int
    observable_rank: int
    observable_rank_mod_detectors: int
    intersection_rank: int
    covered_rank: int
    determined_rank: int
    missing_rank: int
    complete: bool
    detector_dependencies: tuple[ParityRelation, ...]
    observable_dependencies: tuple[ParityRelation, ...]
    observables_in_detector_span: tuple[int, ...]
    intersection: tuple[ParityRelation, ...]
    missing_parities: tuple[MissingParity, ...]


def _mask(indices):
    row = 0
    for i in indices:
        row ^= 1 << i
    return row


def _bits(row):
    while row:
        bit = row & -row
        yield bit.bit_length() - 1
        row ^= bit


class _Basis:
    """Eliminate packed rows while applying the same XORs to a companion row."""

    def __init__(self):
        self.pivots: dict[int, tuple[int, int]] = {}

    def __len__(self):
        return len(self.pivots)

    def copy(self) -> _Basis:
        result = _Basis()
        result.pivots = self.pivots.copy()
        return result

    def reduce(self, row: int, companion: int = 0) -> tuple[int, int]:
        while row:
            pivot = row.bit_length() - 1
            if pivot not in self.pivots:
                break
            other, source = self.pivots[pivot]
            row ^= other
            companion ^= source
        return row, companion

    def insert(self, row: int, companion: int = 0) -> tuple[int, int]:
        """Return the new pivot or a zero residual with a dependency witness."""
        row, companion = self.reduce(row, companion)
        if row:
            self.pivots[row.bit_length() - 1] = row, companion
        return row, companion


def _physical_circuit(ideal: stim.Circuit) -> stim.Circuit:
    # Flows normally allow arbitrary inputs. Match Stim's implicit |0> inputs
    # even when a file measures qubits without an explicit preparation.
    physical = stim.Circuit()
    if ideal.num_qubits:
        physical.append("R", range(ideal.num_qubits))
    for op in ideal.flattened():
        if op.name in ("DETECTOR", "OBSERVABLE_INCLUDE", "QUBIT_COORDS"):
            continue
        if op.num_measurements and op.name != "MPP":
            # Decomposing e.g. MX !0 in Stim 1.15 can produce an invalid H !0.
            # Inversions affect affine offsets only, even with Pauli feedback.
            physical.append(op.name, [t.value for t in op.targets_copy()])
        else:
            physical.append(op)
    # In Stim 1.15 a multi-product MPP or a repeated target in MR can
    # associate a flow with the wrong record. Decompose on this copy only.
    return physical.decomposed()


def _pauli_mask(pauli: stim.PauliString, n: int) -> int:
    if not pauli.weight:
        return 0
    x, z = pauli.to_numpy(bit_packed=True)
    return int.from_bytes(x, "little") | (int.from_bytes(z, "little") << n)


def _record_parities(physical: stim.Circuit):
    # Eliminate *both* Pauli endpoints. Products of generators can have
    # trivial endpoints even if the individual generators do not.
    endpoints = _Basis()
    n = physical.num_qubits
    for flow in physical.flow_generators():
        boundary = _pauli_mask(flow.input_copy(), n) | (_pauli_mask(flow.output_copy(), n) << (2 * n))
        residual, records = endpoints.insert(boundary, _mask(flow.measurements_copy()))
        if not residual and records:
            yield records


def check_completeness(circuit: stim.Circuit, index: RecordIndex) -> CompletenessReport:
    """Verify deterministic annotations and compute their span and a complement."""
    detectors = index.detector_records
    obs_ids = sorted(index.observable_records)
    nd = len(detectors)
    # Whole-circuit flows and their lineage can require quadratic storage.
    # Check widths before asking Stim to allocate a tableau for sparse IDs.
    width = max(index.num_measurements + 2 * circuit.num_qubits, nd + len(obs_ids))
    if width > _MAX_COLUMNS:
        raise ValueError(f"Completeness analysis exceeds the {_MAX_COLUMNS}-column limit for flows or annotations")

    ideal = circuit.without_noise()
    ideal.detector_error_model(allow_gauge_detectors=False)
    physical = _physical_circuit(ideal)
    if physical.num_measurements != index.num_measurements:
        raise ValueError("Physical reference changed the measurement count")

    # A sparse input can still produce a quadratic number of witness terms.
    terms = 0

    def reserve_terms(row: int) -> None:
        nonlocal terms
        terms += row.bit_count()
        if terms > _MAX_WITNESS_TERMS:
            raise ValueError(f"Completeness report exceeds {_MAX_WITNESS_TERMS} witness terms")

    def relation(source: int) -> ParityRelation:
        reserve_terms(source)
        # Use compact provenance columns even for sparse OBSERVABLE_INCLUDE IDs.
        return ParityRelation(
            tuple(_bits(source & ((1 << nd) - 1))),
            tuple(obs_ids[i] for i in _bits(source >> nd)),
        )

    joint = _Basis()
    detector_deps = []
    for i, records in enumerate(detectors):
        residual, source = joint.insert(_mask(records), 1 << i)
        if not residual:
            detector_deps.append(relation(source))
    detector_rank = len(joint)
    observable_rows = [_mask(index.observable_records[key]) for key in obs_ids]
    in_detectors = tuple(key for key, row in zip(obs_ids, observable_rows) if not joint.reduce(row)[0])

    # Add only independent observable rows to the joint basis. A dependency
    # here then witnesses a nonzero direction in the intersection.
    obs = _Basis()
    observable_deps = []
    intersection = []
    for i, row in enumerate(observable_rows):
        bit = 1 << (nd + i)
        residual, source = obs.insert(row, bit)
        if not residual:
            observable_deps.append(relation(source))
            continue
        residual, source = joint.insert(row, bit)
        if not residual:
            intersection.append(relation(source))
    covered_rank = len(joint)

    # Obtain signs from the original ideal circuit, including inversions
    # and padding. Any noiseless branch agrees on a deterministic parity.
    reference = int.from_bytes(ideal.reference_sample(bit_packed=True), "little")
    determined = _Basis()
    missing = []
    for row in _record_parities(physical):
        determined.insert(row)
        residual, _ = joint.insert(row)
        if residual:
            reserve_terms(residual)
            value = bool((reference & residual).bit_count() % 2)
            missing.append(MissingParity(tuple(_bits(residual)), value))
    if len(joint) != len(determined):
        raise ValueError("Deterministic annotations disagree with the physical Stim flow space")

    return CompletenessReport(
        num_measurements=index.num_measurements,
        num_detectors=nd, num_observables=len(obs_ids),
        detector_rank=detector_rank, observable_rank=len(obs),
        observable_rank_mod_detectors=covered_rank - detector_rank,
        intersection_rank=len(intersection), covered_rank=covered_rank,
        determined_rank=len(determined), missing_rank=len(missing), complete=not missing,
        detector_dependencies=tuple(detector_deps),
        observable_dependencies=tuple(observable_deps),
        observables_in_detector_span=in_detectors,
        intersection=tuple(intersection), missing_parities=tuple(missing),
    )
