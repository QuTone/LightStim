"""Handoff data only. No simulation or protocol construction is required."""

import numpy as np
import pytest
import stim

from lightstim.evaluation import DeliveryContext, FramedPauli, LogicalIntentReport


pytestmark = pytest.mark.smoke


def test_handoff_keeps_the_prefix_and_frame_at_delivery():
    circuit = stim.Circuit("M 2 3")
    records = [0]
    outputs = [["data", 0]]
    pair = [FramedPauli("X0*X1", ()), FramedPauli("Z0", (1,))]
    delivery = DeliveryContext(
        circuit, data_qubits=(0, 1), checks=(FramedPauli("-Z0*Z1", records),),
        logical_xz=[pair], outputs=outputs, postselect=[(records, 1)],
    )
    circuit.append("M", [0, 1])
    delivery.prefix.clear()
    records.append(1)
    outputs[0][0] = "other"
    pair.reverse()
    assert delivery.prefix == stim.Circuit("M 2 3")
    assert delivery.outputs == (("data", 0),)
    assert delivery.checks == (FramedPauli("-Z0*Z1", (0,)),)
    assert delivery.logical_xz == ((FramedPauli("X0*X1", ()), FramedPauli("Z0", (1,))),)
    assert delivery.postselect == (((0,), 1),)


@pytest.mark.parametrize("program", [stim.Circuit("H 0"), "H 0\nR_Z(0.25) 0\n"])
def test_unknown_rules_are_preserved(program):
    delivery = DeliveryContext(
        program, data_qubits=(0,), checks=(), postselect=None,
        logical_xz=((FramedPauli("X0", None), FramedPauli("Z0", ())),),
    )
    assert delivery.prefix == program
    assert delivery.outputs is None
    assert delivery.postselect is None
    x, z = delivery.logical_xz[0]
    assert x.records is None and z.records == ()


def test_postselection_copies_integer_bits():
    bit = np.array(0)
    context = DeliveryContext(
        stim.Circuit("M 1"), data_qubits=(0,), checks=(), postselect=(((0,), bit),),
        logical_xz=((FramedPauli("X0", ()), FramedPauli("Z0", ())),),
    )
    bit[...] = 1
    assert context.postselect == (((0,), 0),)
    assert type(context.postselect[0][1]) is int


def test_invalid_physical_inputs():
    with pytest.raises(ValueError, match="Hermitian"):
        FramedPauli("+iX", ())
    with pytest.raises(ValueError, match="nonnegative"):
        FramedPauli("X0", (-1,))
    pair = (FramedPauli("X0", ()), FramedPauli("Z0", ()))
    values = dict(prefix=stim.Circuit(), data_qubits=(0,), checks=(), logical_xz=(pair,))
    with pytest.raises(ValueError, match="postselection bit"):
        DeliveryContext(**values, postselect=(((), 2),))
    with pytest.raises(ValueError, match="output address"):
        DeliveryContext(**values, postselect=(), outputs=())


def test_report_counts_attempts_before_postselection():
    report = LogicalIntentReport(
        status="mismatch", shots=8, accepted=2, mismatches=1,
        first_mismatch_shot=6, detail="Logical Z was -1, expected +1",
    )
    assert report.first_mismatch_shot == 6
    with pytest.raises(ValueError, match="accepted shot"):
        LogicalIntentReport(status="consistent", shots=8, accepted=0, mismatches=0)
    with pytest.raises(ValueError, match="mismatch count"):
        LogicalIntentReport(status="consistent", shots=8, accepted=2, mismatches=1)
    with pytest.raises(ValueError, match="mismatches <= accepted"):
        LogicalIntentReport(status="mismatch", shots=8, accepted=2, mismatches=3)
