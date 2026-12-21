"""Projection and validation at the optional gap API boundary."""

import numpy as np
import pytest
import stim

from lightstim.simulation.complementary_gap import ComplementaryGap
from lightstim.simulation.decoder_backend import DecoderConfig


def test_target_and_column_order_survive_repeat_and_projection():
    dem = stim.DetectorErrorModel("""
        repeat 2 {
            error(0.1) D0 L2
            error(0.2) D0 L0
            shift_detectors 1
        }
        detector D0
    """)
    subset = [2, 0]
    request = ComplementaryGap(observable=2, detector_indices=subset)
    subset.clear()
    model = request.compile(dem)
    assert model.detector_indices == (2, 0)
    rows = np.array([[1, 0, 0], [1, 1, 0], [1, 0, 1]], dtype=bool)
    result = model.compute(rows)
    # D1 is hidden. Its L2-only mechanism remains a possible logical fault.
    assert result.valid.tolist() == [True, True, False]
    np.testing.assert_allclose(result.gap[:2], np.log(9 / 4), atol=1e-6)
    assert result.preferred_sector[:2].tolist() == [0, 0]
    assert ComplementaryGap(0, detector_indices=[0, 2]).compile(dem).compute(
        rows[:1]
    ).preferred_sector[0] == 1
    with pytest.raises(ValueError, match="L1"):
        ComplementaryGap(1).compile(dem)


def test_hidden_edges_preserve_logical_noise_and_cancel_xors():
    dem = stim.DetectorErrorModel("""
        error(0.2) D0 D0 L0
        error(0.1) D1 ^ D0 L0 L0
        error(0) D0 L0
    """)
    model = ComplementaryGap(detector_indices=[]).compile(dem)
    assert model.compute(np.empty((0, 2), dtype=bool)).gap.shape == (0,)
    result = model.compute([[0, 0], [1, 1]])
    np.testing.assert_allclose(result.gap, np.log(4), atol=1e-6)


@pytest.mark.parametrize("kwargs", [
    {"observable": True}, {"observable": -1}, {"detector_indices": [0, 0]},
    {"detector_indices": [1.0]}, {"decoder": "bposd"},
    {"decoder": DecoderConfig("mwpm", backend="gpu")},
])
def test_invalid_request(kwargs):
    with pytest.raises(ValueError):
        ComplementaryGap(**kwargs)


def test_model_and_syndrome_validation():
    dem = stim.DetectorErrorModel("error(0.1) D0 L0")
    with pytest.raises(ValueError, match="detector_indices"):
        ComplementaryGap(detector_indices=[1]).compile(dem)
    with pytest.raises(ValueError, match="probabilities"):
        ComplementaryGap().compile(stim.DetectorErrorModel("error(1) L0"))
    model = ComplementaryGap().compile(dem)
    for invalid in ([[1, 0]], [1], [[0.5]], [[256]], [[-1]]):
        with pytest.raises(ValueError):
            model.compute(invalid)
