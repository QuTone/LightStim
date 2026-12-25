import json

import pytest

from lightstim.ir.qec_system import QECSystem
from lightstim.qec_code.bacon_shor import BaconShorCode
from lightstim.qec_code.surface_code.rotated import RotatedSurfaceCode
from lightstim.visualize import structure_data
from lightstim.visualize.patch_html import patch_view_data


def test_projection_preserves_declared_support_and_registered_ids():
    system = QECSystem()
    system.add_patch(BaconShorCode(distance=3), name="subsystem")
    block = system.add_patch(RotatedSurfaceCode(distance=3), name="data", offset=(20, 0))
    q = min(block.data_indices)
    system.disable_data_qubits([q])
    data = structure_data(system)
    assert data["schema"] == "lightstim.structure.v1"
    assert data["scope"] == "system"
    assert data["unregistered_qubits"] == []
    assert dict(data["patches"][1]["local_to_global"]) == system.local_to_global_map["data"]
    operators = data["operators"]
    assert len({op["id"] for op in operators}) == len(operators)
    assert any(op["category"] == "gauge" for op in operators)
    affected = [op for op in operators if q in dict(op.get("declared_support", []))]
    assert affected and all(q not in dict(op["support"]) for op in affected)
    assert json.loads(json.dumps(data)) == data


def test_patch_data_preserves_sign_without_a_viewer_size_limit():
    patch = RotatedSurfaceCode(distance=17)
    patch.stabilizers[0]["sign"] = -1
    snapshot = structure_data(patch)
    assert snapshot["scope"] == "patch"
    assert len(snapshot["qubits"]) > 500
    assert snapshot["operators"][0]["sign"] == -1
    with pytest.raises(ValueError, match="500"):
        patch_view_data(patch)


def test_patch_declarations_survive_system_deduplication():
    patch = RotatedSurfaceCode(distance=3)
    patch.stabilizers.append(dict(patch.stabilizers[0]))
    system = QECSystem()
    system.add_patch(patch, name="code")
    snapshot = structure_data(system)
    declared = snapshot["patches"][0]["declarations"]
    assert len(declared) == len(snapshot["operators"]) + 1
    assert len(set(d["id"] for d in declared)) == len(declared)
    assert declared[0]["support"] == declared[len(patch.stabilizers) - 1]["support"]


def test_numpy_indices_preserve_support_in_registered_and_declared_checks():
    import numpy as np

    patch = RotatedSurfaceCode(distance=3)
    record = patch.stabilizers[0]
    record["pauli"] = {np.int64(q): factor for q, factor in record["pauli"].items()}
    record["sign"] = -1
    local = structure_data(patch)["operators"][0]
    system = QECSystem()
    system.add_patch(RotatedSurfaceCode(distance=3), name="first")
    registered = system.add_patch(patch, name="second", offset=(20, 0))
    mapping = system.local_to_global_map["second"]
    expected = sorted([mapping[q], factor] for q, factor in local["support"])
    assert expected != local["support"]
    assert registered.stabilizers[0]["pauli"] == dict(expected)

    snapshot = structure_data(system)
    declared = snapshot["patches"][1]["declarations"][0]
    active = next(op for op in snapshot["operators"] if op["patch"] == "second")
    for op in (declared, active):
        assert op["support"] == expected
        assert op["sign"] == local["sign"] == -1
        assert op["weight"] == local["weight"] == 2
    assert json.loads(json.dumps(snapshot)) == snapshot


@pytest.mark.parametrize("key", ["1", 1.0, True])
def test_invalid_pauli_key_is_not_dropped_or_reinterpreted(key):
    patch = RotatedSurfaceCode(distance=3)
    patch.stabilizers[0]["pauli"] = {key: "X"}
    with pytest.raises(ValueError, match="index"):
        QECSystem().add_patch(patch)


class _Index:
    """An integer-like ID with object identity for hashing and equality."""

    def __init__(self, value):
        self.value = value

    def __index__(self):
        return self.value


@pytest.mark.parametrize("wrap_data", [False, True])
def test_logical_indices_match_across_registration_and_structure(wrap_data):
    patch = RotatedSurfaceCode(distance=3)
    logical = patch.logical_ops[0]
    logical["pauli"] = {_Index(q): factor for q, factor in logical["pauli"].items()}
    logical["sign"] = -1
    order = list(reversed(logical["data_indices"]))
    logical["data_indices"] = [_Index(q) for q in order] if wrap_data else order

    system = QECSystem()
    system.add_patch(RotatedSurfaceCode(distance=3), name="first")
    placed = system.add_patch(patch, name="second", offset=(20, 0))
    registered = next(op for op in system.logical_ops if op["patch_name"] == "second")
    mapping = system.local_to_global_map["second"]
    expected = {mapping[q]: "Z" for q in order}
    assert len(expected) == 3
    for record in (placed.logical_ops[0], registered):
        assert record["pauli"] == expected
        assert record["data_indices"] == [mapping[q] for q in order]
        assert record["sign"] == -1
    declarations = structure_data(system)["patches"][1]["declarations"]
    declared = next(op for op in declarations if op["category"] == "logical")
    assert dict(declared["support"]) == expected
    assert declared["sign"] == -1
    placed.logical_ops[0]["pauli"].clear()
    assert registered["pauli"] == expected


@pytest.mark.parametrize("key", [True, 1.0, _Index(9999)])
def test_invalid_logical_data_indices_are_rejected(key):
    patch = RotatedSurfaceCode(distance=3)
    patch.logical_ops[0]["data_indices"][0] = key
    with pytest.raises(ValueError, match="index"):
        QECSystem().add_patch(patch)
