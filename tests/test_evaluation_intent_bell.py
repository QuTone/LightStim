"""Two d=3 rotated patches, with and without a ZZ surgery before readout."""

import pytest
import stim

from lightstim.evaluation import DeliveryContext, Evaluation, FramedPauli, LogicalIntent, verify_logical_intent
from lightstim.protocols.rotated_surface_ppm import RotatedSurfacePPMExperiment, RotatedSurfacePPMStep
from lightstim.qec_code.surface_code.rotated.ppm import RotatedSurfacePatchPlacement, origin_of


pytestmark = pytest.mark.smoke
A, B = ("A", 0), ("B", 0)
CHECKS = (
    "X1*X2", "Z1*Z2*Z7*Z8", "Z3*Z9", "X2*X3*X8*X9",
    "Z7*Z13", "Z8*Z9*Z14*Z15", "X7*X8*X13*X14", "X14*X15",
    "X18*X19", "Z18*Z19*Z24*Z25", "Z20*Z26", "X19*X20*X25*X26",
    "Z24*Z30", "Z25*Z26*Z31*Z32", "X24*X25*X30*X31", "X31*X32",
)
# Fixed for this schedule. The corridor MX layer removes five extra X factors
# from the merged X representative. Keep both Bell sign corrections on B.
CORRIDOR = (112, 115, 118, 121, 124)
XX = (92, 93) + CORRIDOR
ZZ = (81, 82, 84, 85, 94, 97, 98, 101, 102, 105, 106, 107, 108, 109, 110, 111)


def _build(steps, basis_b):
    patches = [
        RotatedSurfacePatchPlacement(name, origin_of(i, 0, 3, seam=True), 3, "X_horizontal")
        for name, i in (("A", 0), ("B", 2))
    ]
    states = {"A": "X", "B": basis_b}
    exp = RotatedSurfacePPMExperiment(
        patches, steps, initial_states=states, final_measure_states=states, rounds_init=1, rounds=3,
    )
    return exp, exp.build()


def _context(circuit, rows, x_b, z_b):
    return DeliveryContext.from_stim(
        circuit, delivery_tick=circuit.num_ticks - 1, outputs=(A, B), postselect=(),
        data_qubits=(1, 2, 3, 7, 8, 9, 13, 14, 15, 18, 19, 20, 24, 25, 26, 30, 31, 32),
        checks=tuple(FramedPauli(p, row) for p, row in zip(CHECKS, rows)),
        logical_xz=(
            (FramedPauli("X1*X7*X13", ()), FramedPauli("Z1*Z2*Z3", ())),
            (FramedPauli("X18*X24*X30", x_b), FramedPauli("Z18*Z19*Z20", z_b)),
        ),
    )


def test_bell_after_zz_split():
    step = RotatedSurfacePPMStep([("A", "Z"), ("B", "Z")], route=[(1, 0)])
    exp, circuit = _build([step], "X")
    assert exp.ppm_outcomes[0].records_post_split == ZZ
    # Two boundary checks also acquire signs from the corridor measurements.
    rows = [(i,) for i in range(80, 87)] + [(95, 113, 114), (104, 124, 125)] + [(i,) for i in range(87, 94)]
    ctx = _context(circuit, rows, XX, ZZ)
    prefix = ctx.prefix
    assert prefix.num_measurements == 127 and prefix.num_observables == 0
    assert not prefix.compile_detector_sampler(seed=31).sample(128).any()
    assert not prefix.reference_detector_and_observable_signs()[0].any()
    coverage = Evaluation(prefix).verify_completeness()
    assert prefix.num_detectors == coverage.detector_rank == coverage.determined_rank == 96
    # Independent check of the declared signs, including both joint logicals.
    flows = [stim.Flow(output=stim.PauliString(p), measurements=r) for p, r in zip(CHECKS, rows)]
    flows.append(stim.Flow(output=stim.PauliString("X1*X7*X13*X18*X24*X30"), measurements=XX))
    flows.append(stim.Flow(output=stim.PauliString("Z1*Z2*Z3*Z18*Z19*Z20"), measurements=ZZ))
    assert prefix.has_all_flows(flows, unsigned=False)

    def check(delivery, x="+XX", z="+ZZ"):
        intent = LogicalIntent({"stabilizers": [x, z]}, outputs=[A, B])
        return verify_logical_intent(delivery, intent, shots=64, seed=31)

    assert check(ctx).status == "consistent"
    assert check(ctx, x="-XX").mismatches == 64
    assert check(ctx, z="-ZZ").mismatches == 64
    assert check(ctx, x="-YY").status == "consistent"  # XX times ZZ equals -YY.
    incomplete = check(_context(circuit, rows, (92, 93), ZZ))
    assert 0 < incomplete.mismatches < incomplete.accepted == 64
    assert "logical" in incomplete.detail
    # Neither marginal has a definite X value.
    single = LogicalIntent("+X", outputs=[A])
    assert verify_logical_intent(ctx, single, shots=4).mismatches == 4


def test_ordered_output_selection_on_independent_patches():
    _, circuit = _build([], "Z")
    ctx = _context(circuit, [(i,) for i in range(16)], (), ())
    target = {"product": ["+Z", "+X"]}
    for order, expected in [([B, A], "consistent"), ([A, B], "mismatch")]:
        intent = LogicalIntent(target, outputs=order)
        assert verify_logical_intent(ctx, intent, shots=8).status == expected
    assert verify_logical_intent(ctx, LogicalIntent("+Z", outputs=[B]), shots=8).status == "consistent"
