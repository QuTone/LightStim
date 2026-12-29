"""Compile a fixed decoder rule and check its in-circuit record layout."""

import sys

import numpy as np
import pytest
import stim

from lightstim.simulation.decoder_backend import (
    DecoderContext, DecodeResult, FeedbackTable, compile_feedback_table, get_decoder,
)
from lightstim.simulation.simulator_backend import ClifftSampler

from .test_clifft_backend import clifft_python


pytestmark = pytest.mark.smoke


def _matching_table(targets=(1, 0)):
    # Each detector identifies one independent logical flip.
    context = DecoderContext(dem=stim.DetectorErrorModel(
        "error(0.1) D0 L0\nerror(0.2) D1 L1"
    ))
    return compile_feedback_table(
        get_decoder("pymatching"), context, target_observables=targets,
    )


def test_compile_and_export_without_clifft(monkeypatch):
    monkeypatch.setitem(sys.modules, "clifft", None)
    monkeypatch.setenv("CLIFFT_PYTHON", "missing-clifft-python")
    table = _matching_table()
    assert table == FeedbackTable(2, (1, 0), (0, 2, 1, 3))
    assert table.to_clifft("flips", rec_offsets=(-1, -3)) == (
        "CONTROL_TABLE[flips](0,2,1,3)\n"
        "MCONTROL[flips](2) rec[-1] rec[-3]\n"
    )
    assert _matching_table([0]).entries == (0, 0, 1, 1)


def test_clifft_uses_adjusted_syndromes_and_requested_target_order(clifft_python):
    # The first detector has reference one. Materialize its event bit before
    # lookup. The second detector already has reference zero.
    text = "RX 0 1\nM 0 1\nMPAD 1\nMPARITY rec[-3] rec[-1]\n"
    text += _matching_table().to_clifft("flips", rec_offsets=(-1, -3))
    with ClifftSampler(text, python_executable=clifft_python, seed=19) as sampler:
        raw0, raw1, ref0, event0, flip1, flip0 = sampler.sample_batch(128).measurements.T
    assert len(set(zip(raw0, raw1))) == 4
    assert np.all(ref0 == 1)
    np.testing.assert_array_equal(event0, raw0 ^ 1)
    np.testing.assert_array_equal(flip1, raw1)
    np.testing.assert_array_equal(flip0, event0)


class _RejectLast:
    def compile(self, context):
        return self

    def decode_batch(self, syndromes):
        return DecodeResult(syndromes[:, :1], converged=~syndromes.all(axis=1))


def test_failure_after_first_batch_rejects_the_whole_table():
    context = DecoderContext(dem=stim.DetectorErrorModel("detector D8\nlogical_observable L0"))
    with pytest.raises(ValueError, match="No converged prediction for syndrome 111111111"):
        compile_feedback_table(_RejectLast(), context, target_observables=[0])


@pytest.mark.parametrize("targets", [(), (1, 1), (-1,), (2,), (True,), tuple(range(33))])
def test_invalid_targets(targets):
    with pytest.raises(ValueError, match="observable"):
        _matching_table(targets)


def test_reject_padding_in_either_source_of_observables():
    sparse = stim.Circuit("X_ERROR(0.1) 0\nM 0\nDETECTOR rec[-1]\nOBSERVABLE_INCLUDE(1) rec[-1]")
    full = sparse + stim.Circuit("OBSERVABLE_INCLUDE(0) rec[-1]")
    dem = stim.DetectorErrorModel("error(0.1) D0 L1")
    decoder = get_decoder("pymatching")
    for context in (
        DecoderContext(dem=dem), DecoderContext(sparse),
        DecoderContext(full, dem=dem), DecoderContext(sparse, dem=full.detector_error_model()),
    ):
        with pytest.raises(ValueError, match="observable L0"):
            compile_feedback_table(decoder, context, target_observables=[0])
        table = compile_feedback_table(decoder, context, target_observables=[1])
        assert table.entries == (0, 1)


def test_repeat_preserves_declared_unaffected_targets_and_gaps():
    dem = stim.DetectorErrorModel("""
        repeat 2 {
            error(0.1) D0 L2
            logical_observable L0
            shift_detectors 1
        }
    """)
    context = DecoderContext(dem=dem)
    decoder = get_decoder("pymatching")
    with pytest.raises(ValueError, match="observable L1"):
        compile_feedback_table(decoder, context, target_observables=[1])
    table = compile_feedback_table(decoder, context, target_observables=[2, 0])
    assert table.entries == (0, 2, 2, 0)


@pytest.mark.parametrize("model", ["logical_observable L0", "error(0.1) D16 L0"])
def test_reject_invalid_input_width_before_compiling(model):
    context = DecoderContext(dem=stim.DetectorErrorModel(model))
    with pytest.raises(ValueError, match="1 to 16"):
        compile_feedback_table(_RejectLast(), context, target_observables=[0])


def test_validate_packed_entries_and_record_wiring():
    for entries in [(0,), (0, -1), (1, 2)]:
        with pytest.raises(ValueError, match="packed prediction"):
            FeedbackTable(1, (0,), entries)
    table = _matching_table()
    with pytest.raises(ValueError, match="name"):
        table.to_clifft("bad]name", rec_offsets=[-1, -2])
    for offsets in [(-1,), (0, -1), (-2, 1), (-2, -1.0)]:
        with pytest.raises(ValueError, match="negative rec offset"):
            table.to_clifft("flips", rec_offsets=offsets)
