"""Relay-BP native and Sinter-facing behavior without the LDPC 2 integration."""

import numpy as np
import pytest
import stim
from conftest import importorskip_safe

from lightstim.simulation.decoder_backend import (
    DecoderContext,
    compile_decoder,
    get_decoder,
)


@pytest.fixture(scope="module", autouse=True)
def _relay():
    importorskip_safe("relay_bp")


def _decoder(**kwargs):
    return get_decoder(
        "relay-bp", pre_iter=5, num_sets=2, set_max_iter=5,
        stop_nconv=1, gamma_dist_interval=[-0.24, 0.66], **kwargs,
    )


def test_relay_batch_flags_offsets_and_empty_batch():
    dem = stim.DetectorErrorModel("""
        error(1) D0 L0
        error(0.1) D1 D2 L8
        error(0) D2
    """)
    ctx = DecoderContext(dem=dem)
    priors = ctx.matrices[2].copy()
    decoder = _decoder()
    compiled = compile_decoder(decoder, ctx)
    rows = np.array([[1, 0, 0], [1, 1, 1], [1, 1, 0], [0, 0, 0]], dtype=np.uint8)
    expected = rows.copy()
    result = compiled.decode_batch(rows)
    assert result.predictions[:2, [0, 8]].tolist() == [[1, 0], [1, 1]]
    assert result.converged.tolist() == [True, True, False, False]
    assert result.iterations.shape == (4,)
    assert compiled.decode_batch(rows[:0]).predictions.shape == (0, 9)
    np.testing.assert_array_equal(rows, expected)
    np.testing.assert_array_equal(ctx.matrices[2], priors)

    packed = decoder.compile_decoder_for_dem(dem=dem)
    out = packed.decode_shots_bit_packed(
        bit_packed_detection_event_data=np.packbits(rows, axis=1, bitorder="little"),
    )
    np.testing.assert_array_equal(out, np.packbits(result.predictions, axis=1, bitorder="little"))
    np.testing.assert_array_equal(packed.last_flags, result.converged)


def test_relay_pruning_all_channels_retains_logical_bias():
    ctx = DecoderContext(dem=stim.DetectorErrorModel("error(0.99) D0 L2\nerror(0.001) D1 L0"))
    result = compile_decoder(_decoder(threshold=0.02), ctx).decode_batch([[1, 0], [0, 0]])
    assert result.converged.tolist() == [True, False]
    assert result.predictions.tolist() == [[0, 0, 1], [0, 0, 1]]
    with pytest.raises(ValueError, match="threshold"):
        _decoder(threshold=0.6)


def test_relay_hyperedge_is_joint_unless_requested():
    ctx = DecoderContext(dem=stim.DetectorErrorModel("error(0.1) D0 L0 ^ D1 D2 L1"))
    rows = np.array([[1, 0, 0], [1, 1, 1]], dtype=np.uint8)
    joint = compile_decoder(_decoder(), ctx).decode_batch(rows)
    assert joint.converged.tolist() == [False, True]
    split = compile_decoder(_decoder(decomposed_hyperedges=True), ctx).decode_batch(rows)
    assert split.converged.all()
    assert split.predictions.tolist() == [[1, 0], [1, 1]]
    with pytest.raises(ValueError, match="decomposed DEM"):
        compile_decoder(_decoder(decomposed_hyperedges=True), ctx.correlated)


def test_parallel_relay_pipeline_does_not_fork_a_warm_thread_pool(monkeypatch):
    import os

    from lightstim.simulation.decoder_backend import DecoderConfig, SimulationPipeline

    def unsafe_fork():
        pytest.fail("fork would leave the child's native thread pool without its workers")

    # Fail before the fork so that a regression cannot hang the test process.
    monkeypatch.setattr(os, "fork", unsafe_fork, raising=False)
    circuit = stim.Circuit("X_ERROR(0.1) 0\nM 0\nDETECTOR rec[-1]\nOBSERVABLE_INCLUDE(0) rec[-1]")
    for workers in (1, 2):
        stats = SimulationPipeline(
            DecoderConfig("relay-bp", params={"parallel": True}),
            max_shots=512, max_errors=513, batch_size=128, num_workers=workers,
            print_progress=False, progress_poll_interval_sec=0.02,
        ).run(circuit)
        assert stats.shots == 512 and stats.errors == 0
