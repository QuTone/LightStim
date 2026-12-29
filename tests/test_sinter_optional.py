"""The native and packed interfaces work independent of Sinter installation."""

import subprocess
import sys
from textwrap import dedent

import pytest
import stim

from lightstim.simulation.decoder_backend import as_sinter_decoder, get_decoder


def test_core_can_run_with_sinter_unavailable():
    # Start before any plugins have imported Sinter, even on a dev install.
    script = dedent("""
        import sys
        sys.modules["sinter"] = None

        import numpy as np
        import stim
        from lightstim import Evaluation
        from lightstim.evaluation import ComplementaryGap, GapRejection
        from lightstim.simulation.decoder_backend import (
            DecoderContext, as_sinter_decoder, compile_decoder, get_decoder, list_decoders,
        )

        assert not {"mwpf", "tesseract"} & set(list_decoders())
        circuit = stim.Circuit('''
            X_ERROR(0.2) 0
            X_ERROR(0.1) 1
            M 0 1
            DETECTOR rec[-1] rec[-2]
            OBSERVABLE_INCLUDE(0) rec[-2]
        ''')
        metric = ComplementaryGap(decoder="mle")
        rule = GapRejection(2, gap=metric)
        det, obs = circuit.compile_detector_sampler(seed=8).sample(64, separate_observables=True)
        keep = ~det[:, 0]
        counts = Evaluation(circuit).run(shots=64, seed=8, decoder="mwpm", soft_postselection=rule).metrics
        assert counts.accepted == keep.sum() and counts.errors == obs[keep].sum()
        context = DecoderContext(circuit)
        for name in ("mwpm", "mle"):
            plugin = get_decoder(name)
            native = compile_decoder(plugin, context, confidence=metric).decode_batch(det[:4])
            compiled = plugin.compile_decoder_for_dem(dem=context.dem)
            packed = compiled.decode_shots_bit_packed(
                bit_packed_detection_event_data=np.packbits(det[:4], axis=1, bitorder="little")
            )
            np.testing.assert_array_equal(packed, native.predictions)
            np.testing.assert_array_equal(rule.keep(native.confidence), keep[:4])
            try:
                as_sinter_decoder(plugin)
            except ImportError as exc:
                assert "lightstim[sinter]" in str(exc)
            else:
                raise AssertionError("Expected Sinter installation guidance")
    """)
    subprocess.run([sys.executable, "-c", script], check=True, timeout=60)


@pytest.mark.parametrize("name", ["pymatching", "mle-ilp"])
def test_core_decoders_retain_real_sinter_interfaces(name):
    sinter = pytest.importorskip("sinter")
    dem = stim.DetectorErrorModel("error(0.25) D0 L0")
    decoder = get_decoder(name)
    for plugin in (decoder, as_sinter_decoder(decoder)):
        assert isinstance(plugin, sinter.Decoder)
        assert isinstance(plugin.compile_decoder_for_dem(dem=dem), sinter.CompiledDecoder)
