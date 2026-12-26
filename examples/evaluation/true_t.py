"""Test an encoded T state with Clifft, including an undetected logical fault.

The record indices, frame and probes apply only to this d=3 schedule.
See docs/api/evaluation.md for the physical predictions and installation.
"""

from importlib.metadata import version
import json
import math

import numpy as np

from lightstim import Evaluation
from lightstim.evaluation import LogicalIntent
from lightstim.protocols.color_rzz_injection import ColorRZZInjectionExperiment
from lightstim.qec_code.color_code import to_clifft_text
from lightstim.simulation.simulator_backend import ClifftSampler


SEED = 17
# For each face measure X then Z. A frame bit of 1 reverses the expected sign.
FACES = ("0124", "1235", "2456")
CHECKS = ["*".join(axis + q for q in face) for face in FACES for axis in "XZ"]
FRAME = ((7,), (10, 11), (8,), (10,), (9,), ())
# These representatives need no logical sign correction in this frame.
LOGICAL = ["X1*X2*X6", "X1*Y2*Z3*Z4*X6", "Z2*Z3*Z4"]  # Y = i X Z


def build():
    experiment = ColorRZZInjectionExperiment(
        distance=3, rounds=2, injection="unitary", flag=True,
        readout="none", post_select_mode="full_postselection", noise_model=None,
    )
    proxy = experiment.build()  # Tagged Clifford S in place of the physical rotation.
    assert experiment.plan.x_support == (1, 2, 6) and experiment.plan.z_support == (2, 3, 4)
    audit = Evaluation(proxy)
    records = audit.inspect()
    coverage = audit.verify_completeness()  # This rank check applies to the proxy only.
    assert coverage.detector_rank == coverage.determined_rank == 10
    assert not proxy.reference_detector_and_observable_signs()[0].any()
    assert records.num_measurements == 13 and not records.observable_records
    assert records.tagged_detectors == tuple(range(10))
    # Guard the mapping used by the fixed frame before dropping annotations.
    assert records.detector_records == (
        (0,), (1,), (4,), (5,), (1, 7), (2, 8), (3, 9), (4, 5, 10), (4, 11), (12,),
    )
    return proxy, records.detector_records


def physical_program(proxy, angle, after_rotation, between_rounds):
    lines = to_clifft_text(proxy, angle).splitlines()
    rotation = "R_Z(0.25) 4" if angle > 0 else "R_Z(-0.25) 4"
    assert lines.count(rotation) == 1 and lines.count("M 8 10 12") == 2
    if after_rotation:
        lines.insert(lines.index(rotation) + 1, after_rotation)
    if between_rounds:
        lines.insert(lines.index("M 8 10 12") + 1, between_rounds)
    lines.append("EXP_VAL " + " ".join(CHECKS + LOGICAL))
    return "\n".join(lines) + "\n"


def parities(measurements, rows):
    # XOR over an empty row is zero. Signed bits let us form 1 - 2 * parity.
    bits = measurements.astype(np.int8)
    return np.column_stack([np.bitwise_xor.reduce(bits[:, row], axis=1) for row in rows])


def score(batch, rows):
    measurements = batch.measurements
    assert measurements.shape[1] == 13
    detectors = parities(measurements, rows)
    # The inter-round fault changes both X checks that cover qubit 4.
    np.testing.assert_array_equal(detectors[:, 4], detectors[:, 6])
    keep = ~detectors.any(axis=1)
    result = {
        "shots": len(keep),
        "accepted": int(keep.sum()),
        "triggered": np.flatnonzero(detectors.any(axis=0)).tolist(),
        "conditional_T_fidelity": None,
    }
    if not keep.any():
        return result

    values = batch.expectations[keep]
    signs = 1 - 2 * parities(measurements[keep], FRAME)
    np.testing.assert_allclose(values[:, :6] * signs, 1, atol=1e-8, rtol=0)
    means = dict(zip("XYZ", values[:, 6:].mean(axis=0).tolist()))
    result["logical_means"] = means
    result["conditional_T_fidelity"] = LogicalIntent("T").fidelity(means)[0].fidelity
    return result


def main():
    proxy, rows = build()
    theta = math.pi / 4
    cases = [
        # name, angle, operation after rotation, operation between rounds, shots
        ("ideal", theta, "", "", 256),
        ("inverse_rotation", -theta, "", "", 256),
        ("orthogonal", theta, "Z 4", "", 256),
        ("reject_all", theta, "", "Z 4", 256),
        ("mixed", theta, "Z_ERROR(0.01) 4", "Z_ERROR(0.02) 4", 8192),
    ]
    results = {}
    for name, angle, first, second, shots in cases:
        program = physical_program(proxy, angle, first, second)
        with ClifftSampler(program, seed=SEED, threads=1) as sampler:
            batch = sampler.sample_batch(shots)
            worker_version = sampler.clifft_version
        result = score(batch, rows)
        results[name] = result
        if name == "ideal":
            assert len(np.unique(batch.measurements, axis=0)) == 8
            means = result["logical_means"]
            expected = [math.sqrt(0.5), math.sqrt(0.5), 0]
            np.testing.assert_allclose(list(means.values()), expected, atol=1e-8, rtol=0)
            # Keep the same physical records and change only the target.
            wrong_target = LogicalIntent("T_DAG").fidelity(means)[0].fidelity
            np.testing.assert_allclose(wrong_target, 0.5, atol=1e-8)
            result["conditional_T_DAG_fidelity"] = wrong_target
            assert LogicalIntent("T").fidelity({"X": means["X"]})[0].fidelity is None

    for name, expected in (("ideal", 1), ("inverse_rotation", 0.5), ("orthogonal", 0)):
        case = results[name]
        assert case["accepted"] == case["shots"] and not case["triggered"]
        np.testing.assert_allclose(case["conditional_T_fidelity"], expected, atol=1e-8, rtol=0)
    rejected = results["reject_all"]
    assert rejected["triggered"] == [4, 6] and rejected["accepted"] == 0
    assert rejected["conditional_T_fidelity"] is None
    mixed = results["mixed"]
    assert mixed["triggered"] == [4, 6]
    assert abs(mixed["accepted"] / mixed["shots"] - 0.98) < 0.01
    assert abs(mixed["conditional_T_fidelity"] - 0.99) < 0.01
    return {
        "versions": {
            "lightstim": version("lightstim"), "stim": version("stim"), "clifft": worker_version,
        },
        "seed": SEED,
        "results": results,
    }


if __name__ == "__main__":
    print(json.dumps(main(), indent=2, allow_nan=False))
