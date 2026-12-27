"""Checks for measurement numbering and direct postselection dependencies."""

import numpy as np
import pytest
import stim

from lightstim.evaluation._records import RecordViolation, analyze_records, validate_indices


pytestmark = pytest.mark.smoke


def test_dependencies_match_stim_measurement_converter():
    circuit = stim.Circuit.generated("surface_code:rotated_memory_x", distance=3, rounds=5)
    records = analyze_records(circuit)
    # Flip each measurement alone to recover every nonzero parity coefficient.
    converter = circuit.compile_m2d_converter(skip_reference_sample=True)
    dets, obs = converter.convert(
        measurements=np.eye(circuit.num_measurements, dtype=bool), separate_observables=True,
    )
    assert records.detector_records == tuple(tuple(np.flatnonzero(d)) for d in dets.T)
    assert records.observable_records == {i: tuple(np.flatnonzero(o)) for i, o in enumerate(obs.T)}


def test_products_padding_and_observable_fragments():
    circuit = stim.Circuit("""
        MPAD 0 1
        MPP !X0*X1 Z2*Z3
        OBSERVABLE_INCLUDE(5) rec[-1] rec[-2] rec[-4]
        DETECTOR rec[-1] rec[-1] rec[-3]
        M !4
        OBSERVABLE_INCLUDE(5) rec[-1] rec[-2]
        OBSERVABLE_INCLUDE(9) rec[-1] rec[-1]
    """)
    records = analyze_records(circuit)
    assert records.num_measurements == circuit.num_measurements == 5
    assert records.measurement_gates == ("MPAD", "MPAD", "MPP", "MPP", "M")
    assert records.detector_records == ((1,),)
    assert records.observable_records == {5: (0, 2, 4), 9: ()}
    assert records.audit(detector_indices=[0], observable_indices=[9], available_measurements=2).status == "ok"


def test_nested_repeat_crosses_iteration_boundaries():
    circuit = stim.Circuit("""
        M !0
        REPEAT 2 {
            M 1
            DETECTOR rec[-1] rec[-2]
            REPEAT 2 {
                M 0
                DETECTOR[post-select] rec[-1] rec[-2]
                OBSERVABLE_INCLUDE(7) rec[-1] rec[-2]
            }
        }
    """)
    records = analyze_records(circuit)
    assert records == analyze_records(circuit.flattened())
    assert records.detector_records == tuple((i, i + 1) for i in range(6))
    assert records.observable_records == {7: (1, 3, 4, 6)}
    assert records.tagged_detectors == (1, 2, 4, 5)

    selection = dict(detector_indices=records.tagged_detectors, observable_indices=[7])
    assert records.audit(**selection, available_measurements=None).status == "unknown"
    assert records.audit(**selection, available_measurements=7).status == "ok"
    audit = records.audit(**selection, available_measurements=6)
    assert audit.status == "violation"
    assert audit.violations == (RecordViolation("detector", 5, 6, "M"), RecordViolation("observable", 7, 6, "M"))
    assert str(audit.violations[0]) == "D5 uses measurement 6 from M"


def test_boundary_counts_products_inside_repeats_and_uses_surviving_xor_terms():
    circuit = stim.Circuit("""
        REPEAT 2 {
            MPP Z0*Z1 X2*X3
        }
        TICK[live-boundary]
        M 0
        DETECTOR rec[-2] rec[-1] rec[-1]
        OBSERVABLE_INCLUDE(2) rec[-1]
    """)
    records = analyze_records(circuit)
    assert records.live_boundary == 4
    audit = records.audit(detector_indices=[0], observable_indices=[2])
    assert audit.violations == (RecordViolation("observable", 2, 4, "M"),)


@pytest.mark.parametrize("source", [
    "TICK[live-boundary]\nTICK[live-boundary]",
    "REPEAT 2 {\n M 0\n TICK[live-boundary]\n}",
])
def test_ambiguous_live_boundary_is_rejected(source):
    with pytest.raises(ValueError, match="Multiple TICK"):
        analyze_records(stim.Circuit(source))


@pytest.mark.parametrize("instruction", [
    "DETECTOR rec[-2] rec[-2]", "OBSERVABLE_INCLUDE(0) rec[-2]", "CX rec[-2] 1",
])
def test_lookback_before_start(instruction):
    with pytest.raises(ValueError, match=r"rec\[-2\]"):
        analyze_records(stim.Circuit("M 0\n" + instruction))


def test_mixed_record_and_pauli_observable_rejected():
    with pytest.raises(ValueError, match="OBSERVABLE_INCLUDE"):
        analyze_records(stim.Circuit("M 0\nOBSERVABLE_INCLUDE(0) rec[-1] X1"))


@pytest.mark.parametrize("limit", [-1, 2, True, 0.5])
def test_invalid_boundary(limit):
    with pytest.raises(ValueError, match="available_measurements"):
        analyze_records(stim.Circuit("M 0")).audit(
            detector_indices=[], observable_indices=[], available_measurements=limit,
        )


def test_validate_declared_ids_even_without_boundary():
    records = analyze_records(stim.Circuit("M 0\nOBSERVABLE_INCLUDE(5) rec[-1]"))
    with pytest.raises(ValueError, match="observable_indices"):
        records.audit(detector_indices=[], observable_indices=[0], available_measurements=None)
    with pytest.raises(ValueError, match="detector_indices"):
        records.audit(detector_indices=[-1], observable_indices=[], available_measurements=1)
    assert validate_indices("targets", [5, 0], {0, 5}) == (5, 0)
    for values in ([0, 0], [True], [0.0], [1]):
        with pytest.raises(ValueError, match="targets"):
            validate_indices("targets", values, {0, 5})


def test_work_limit_counts_nested_loops_and_targets_before_expansion():
    circuit = stim.Circuit("REPEAT 1000000000 {\nREPEAT 2 {\nTICK\n}\n}")
    with pytest.raises(ValueError, match="max_work"):
        analyze_records(circuit)
    with pytest.raises(ValueError, match="max_work"):
        analyze_records(stim.Circuit("M 0 1"), max_work=2)


def test_record_prefix_is_limited_by_delivery():
    marked = analyze_records(stim.Circuit("M 0 1\nTICK[live-boundary]\nM 2"))
    assert marked.available_records(delivery_measurements=1) == range(1)
    assert marked.available_records(delivery_measurements=3) == range(2)
    with pytest.raises(ValueError, match="conflicts"):
        marked.available_records(available_measurements=3, delivery_measurements=1)

    unmarked = analyze_records(stim.Circuit("M 0 1 2"))
    assert unmarked.available_records() is None
    assert unmarked.available_records(delivery_measurements=0) == range(0)
    assert unmarked.available_records(delivery_measurements=2) == range(2)
    assert unmarked.available_records(available_measurements=1, delivery_measurements=2) == range(1)


def test_sparse_visibility_distinguishes_outputs_from_other_readouts_in_one_layer():
    records = analyze_records(stim.Circuit("""
        M 0 1 2
        TICK[live-boundary]
        DETECTOR rec[-3] rec[-1]
        DETECTOR rec[-2]
        OBSERVABLE_INCLUDE(7) rec[-2] rec[-3]
    """))
    visible = records.available_records(available_records=[2, 0])
    assert visible == frozenset({0, 2})
    audit = records.audit(
        detector_indices=[0, 1], observable_indices=[7], available_records=visible,
    )
    assert audit.status == "violation"
    assert audit.violations == (RecordViolation("detector", 1, 1, "M"), RecordViolation("observable", 7, 1, "M"))
    assert records.audit(
        detector_indices=[0], observable_indices=[], available_records=visible,
    ).status == "ok"
    empty = records.available_records(available_records=[])
    assert records.audit(
        detector_indices=[0], observable_indices=[], available_records=empty,
    ).status == "violation"


def test_explicit_records_cannot_exceed_limits_or_replace_explicit_count():
    records = analyze_records(stim.Circuit("M 0 1\nTICK[live-boundary]\nM 2"))
    with pytest.raises(ValueError, match="available_records"):
        records.available_records(available_records=[2])
    with pytest.raises(ValueError, match="available_records"):
        records.available_records(available_records=[1], delivery_measurements=1)
    with pytest.raises(ValueError, match="available_measurements"):
        records.available_records(available_records=[], available_measurements=2)
    for invalid in ([-1], [0, 0], [True], [1.0], [3]):
        with pytest.raises(ValueError, match="available_records"):
            records.available_records(available_records=invalid)
    for invalid in (-1, 4, True, 1.0):
        with pytest.raises(ValueError, match="delivery_measurements"):
            records.available_records(delivery_measurements=invalid)
