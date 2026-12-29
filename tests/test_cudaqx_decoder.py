"""Exercise CUDA-Q's matrix API and the packed Sinter boundary without a GPU."""

import sys
from types import SimpleNamespace

import numpy as np
import stim

from lightstim.simulation.decoder_backend import (
    DecoderContext,
    compile_decoder,
    get_decoder,
)


def test_cudaqx_unpacked_batch_and_sinter_compatibility(monkeypatch):
    calls = []

    def decode_batch(rows):
        assert rows.dtype == np.float64 and rows.flags.c_contiguous
        calls.append(rows)
        return [SimpleNamespace(result=row[[0, 8]]) for row in rows]

    def get_gpu(name, checks, **options):
        assert name == "nv-qldpc-decoder"
        assert checks.flags.c_contiguous and checks.dtype == np.uint8
        np.testing.assert_array_equal(checks, np.eye(9, dtype=np.uint8)[:, [0, 8]])
        np.testing.assert_allclose(options["error_rate_vec"], [0.1, 0.2])
        assert options["scale_factor"] == 0.6 and options["bp_method"] == 1
        return SimpleNamespace(decode_batch=decode_batch)

    monkeypatch.setitem(sys.modules, "cudaq_qec", SimpleNamespace(get_decoder=get_gpu))
    dem = stim.DetectorErrorModel("error(0.1) D0 L9\nerror(0.2) D8 L0")
    decoder = get_decoder("bposd", backend="gpu", bp_method="min_sum", ms_scaling_factor=0.6)
    rows = np.eye(9, dtype=bool)[[0, 8]]
    with monkeypatch.context() as guard:
        def no_packing(*args, **kwargs):
            raise AssertionError("LightStim's native GPU path must stay unpacked")

        guard.setattr(np, "packbits", no_packing)
        guard.setattr(np, "unpackbits", no_packing)
        compiled = compile_decoder(decoder, DecoderContext(dem=dem))
        result = compiled.decode_batch(rows)
        assert result.converged is None
        np.testing.assert_array_equal(result.predictions, np.eye(10, dtype=np.uint8)[[9, 0]])
        assert compiled.decode_batch(rows[:0]).predictions.shape == (0, 10)
        assert len(calls) == 1

    packed = decoder.compile_decoder_for_dem(dem=dem)
    actual = packed.decode_shots_bit_packed(
        bit_packed_detection_event_data=np.array([[1, 254], [0, 255]], np.uint8),
    )
    np.testing.assert_array_equal(actual, [[0, 2], [1, 0]])
    np.testing.assert_array_equal(calls[0], calls[1])


def test_cudaqx_offsets_apply_before_and_after_the_gpu_call(monkeypatch):
    def decode_batch(rows):
        np.testing.assert_array_equal(rows, [[0], [1]])
        return [SimpleNamespace(result=row) for row in rows]

    def get_gpu(name, checks, **options):
        np.testing.assert_array_equal(options["error_rate_vec"], [0.25])
        return SimpleNamespace(decode_batch=decode_batch)

    monkeypatch.setitem(sys.modules, "cudaq_qec", SimpleNamespace(get_decoder=get_gpu))
    ctx = DecoderContext(dem=stim.DetectorErrorModel("error(0.75) D0 L0\nerror(1) L1"))
    decoder = get_decoder("nv-qldpc-decoder", backend="gpu")
    assert compile_decoder(decoder, ctx).decode_batch([[1], [0]]).predictions.tolist() == [[1, 1], [0, 1]]
    np.testing.assert_array_equal(ctx.matrices[2], [0.75, 1.0])
