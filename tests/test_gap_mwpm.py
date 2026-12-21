"""Independent sector-cost checks for complementary MWPM decoding."""

from itertools import product

import numpy as np
import pytest
import stim

from lightstim.noise import NoiseConfig
from lightstim.simulation.complementary_gap import ComplementaryGap, GapResult
from lightstim.simulation.decoder_backend import DecoderConfig

from .test_evaluation_pipeline import _rotated_memory

pytestmark = pytest.mark.smoke


def test_two_sector_weights_match_exhaustive_graph_search():
    # The L0-labelled internal edge requires a change of detector potentials.
    # Each decomposed component is an independent edge in the matching model.
    dem = stim.DetectorErrorModel("""
        error(0.01) D0
        error(0.2) D0 D1 L0
        error(0.1) D1 D2 ^ D2
        error(0.3) D1
    """)
    rows = np.array(list(product(range(2), repeat=3)), dtype=np.uint8)
    costs = np.full((len(rows), 2), np.inf)
    p = np.array([0.01, 0.2, 0.1, 0.1, 0.3])
    for faults in product(range(2), repeat=len(p)):
        a, b, c, d, e = faults
        index = 4 * (a ^ b) + 2 * (b ^ c ^ e) + (c ^ d)
        weight = np.log((1 - p) / p) @ faults
        costs[index, b] = min(costs[index, b], weight)

    result = ComplementaryGap(decoder="mwpm").compile(dem).compute(rows)
    assert isinstance(result, GapResult)
    assert result.valid.all() and result.exact.all()
    np.testing.assert_array_equal(result.preferred_sector, costs.argmin(axis=1))
    # PyMatching internally discretizes edge weights.
    np.testing.assert_allclose(result.gap, np.abs(costs[:, 1] - costs[:, 0]), atol=2e-6)


def test_disconnected_shots_and_exact_ties_are_distinct():
    dem = stim.DetectorErrorModel("""
        error(0.1) D0
        error(0.1) D0 L0
        detector D1
    """)
    model = ComplementaryGap().compile(dem)
    result = model.compute([[0, 0], [0, 1], [1, 0]])
    assert result.valid.tolist() == result.exact.tolist() == [True, False, True]
    assert result.gap[0] == pytest.approx(2 * np.log(9))
    assert result.gap[2] == 0 and result.preferred_sector[2] == 0
    assert model.compute([[0, 0]]).gap[0] == result.gap[0]


def test_check_graphlike_after_projection_of_circuit():
    circuit = stim.Circuit("""
        R 0 1 2 3
        E(0.1) X0 X1 X2 X3
        X_ERROR(0.2) 3
        M 0 1 2 3
        DETECTOR rec[-4]
        DETECTOR rec[-3]
        DETECTOR rec[-2]
        OBSERVABLE_INCLUDE(0) rec[-1]
    """)
    with pytest.raises(ValueError, match="graphlike"):
        ComplementaryGap().compile(circuit)
    gap = ComplementaryGap(detector_indices=[0, 1])
    for source in (circuit, circuit.detector_error_model()):
        result = gap.compile(source).compute([[0, 0, 0]])
        assert result.valid[0] and result.gap[0] == pytest.approx(np.log(4))


def test_projected_parallel_edges_require_finite_odds():
    dem = stim.DetectorErrorModel("error(1e-309) D0 L0\nerror(1e-309) D1 L0")
    with pytest.raises(ValueError, match="finite MWPM log odds"):
        ComplementaryGap(detector_indices=[]).compile(dem)


def test_missing_complement_is_invalid():
    model = ComplementaryGap().compile(stim.DetectorErrorModel("error(0.1) D0 L0"))
    result = model.compute([[0], [1]])
    assert not result.valid.any() and not result.exact.any()


@pytest.mark.parametrize("errors,reason", [
    ("error(0.2) D0 D1 D2 L0", "graphlike"),
    ("error(0.2) D0 D1 L0\nerror(0.1) D1 D2\nerror(0.1) D2 D0", "cycle"),
])
def test_unsupported_matching_models_fail_loudly(errors, reason):
    with pytest.raises(ValueError, match=reason):
        ComplementaryGap().compile(stim.DetectorErrorModel(errors))


def test_unsupported_parameters_are_not_silently_ignored():
    decoder = DecoderConfig("pymatching", params={"unknown": 3})
    with pytest.raises(ValueError, match="parameters"):
        ComplementaryGap(decoder=decoder).compile(stim.DetectorErrorModel("error(0.1) D0 L0"))


def test_memory_gap_is_independent_of_excluded_readout():
    circuit = _rotated_memory(
        live_boundary=True, noise_model="circuit_level_with_idling",
        noise_params=NoiseConfig(p_idle=0.01, p_meas=0.01),
    )
    model = ComplementaryGap(detector_indices=range(20)).compile(circuit)
    rows = circuit.compile_detector_sampler(seed=73).sample(128)
    before = rows.copy()
    result = model.compute(rows)
    np.testing.assert_array_equal(rows, before)
    assert result.valid.all() and np.ptp(result.gap) > 0
    rows[:, 20:] ^= True
    changed = model.compute(rows)
    np.testing.assert_array_equal(changed.gap, result.gap)
    np.testing.assert_array_equal(changed.preferred_sector, result.preferred_sector)
