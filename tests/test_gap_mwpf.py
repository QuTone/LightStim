"""MWPF complementary gaps on small detector error models."""

import numpy as np
import pytest
import stim

from lightstim.simulation.complementary_gap import ComplementaryGap
from lightstim.simulation.complementary_gap import _mwpf
from lightstim.simulation.decoder_backend import DecoderConfig

pytestmark = pytest.mark.smoke


@pytest.fixture
def mwpf():
    pytest.importorskip("mwpf.sinter_decoders")


@pytest.mark.parametrize("a,b,answer", [
    ((1, 2), (5, 9), (3, True, False, 0)),
    ((6, 7), (1, 5), (1, True, False, 1)),
    ((1, 4), (2, 9), (0, False, False, 0)),
    ((2, 4), (1, 2), (0, False, False, 0)),
    ((2, 2), (2, 2), (0, True, True, 0)),
    ((1., 1.), (1. - 1e-16, 1. - 1e-16), (0, True, True, 0)),
])
def test_sector_intervals(a, b, answer):
    assert _mwpf._separation(a, b) == answer


def test_bound_roundoff_and_invalid_intervals():
    for lo in (np.nextafter(1., 0.), np.nextafter(1., 2.)):
        assert _mwpf._interval(lo, 1.) == (1., 1.)
    assert _mwpf._interval(1., 1. + 1e-12) == (1., 1. + 1e-12)
    assert _mwpf._interval(1. + 1e-12, 1.) is None
    for lo, hi in ((1., 0.), (np.nan, 1.), (1., np.inf)):
        with pytest.raises(RuntimeError, match="weight interval"):
            _mwpf._interval(lo, hi)


def test_hyperedge_costs_and_unreachable_rows(mwpf):
    # The separator describes components of a single physical mechanism.
    # Projecting out D3 must preserve their joint probability and L1 label.
    dem = stim.DetectorErrorModel("""
        error(0.2) D0 D1 ^ D2 D3 L1
        error(0.1) D0 D1 D2 L0
        error(0.01) L1
    """)
    config = DecoderConfig("mwpf", params={"cluster_node_limit": 50})
    model = ComplementaryGap(decoder=config, observable=1, detector_indices=[0, 1, 2]).compile(dem)
    rows = np.array([[1, 1, 1, 1], [0, 0, 0, 0], [1, 0, 0, 0], [1, 1, 1, 0]], dtype=bool)
    result = model.compute(rows)
    # For 111, the competing explanations cost log 4 and log 9. For 000,
    # the competing logical fault costs min(log 99, log 4 + log 9).
    np.testing.assert_allclose(result.gap, np.log([9 / 4, 36, 1, 9 / 4]))
    np.testing.assert_array_equal(result.preferred_sector, [1, 0, 0, 1])
    np.testing.assert_array_equal(result.valid, [True, True, False, True])
    np.testing.assert_array_equal(result.exact, result.valid)


def test_near_degenerate_weights_do_not_abort_other_rows(mwpf):
    dem = stim.DetectorErrorModel("error(0.2) D0 L0\nerror(0.200000000001) L0")
    model = ComplementaryGap(decoder="mwpf").compile(dem)
    result = model.compute([[0], [1], [0]])
    assert result.valid[1]
    assert result.gap[1] == pytest.approx(np.log(4))
    assert result.preferred_sector[1] == 1
    # Some solver versions invert the bounds for syndrome zero.
    if result.valid[0]:
        assert result.gap[0] == pytest.approx(np.log(4))
    else:
        assert not result.exact[0] and not result.valid[2]


def test_only_one_feasible_sector(mwpf):
    dem = stim.DetectorErrorModel("error(0.1) D0 L0")
    result = ComplementaryGap(decoder="mwpf").compile(dem).compute([[0], [1]])
    assert not result.valid.any()
    assert not result.exact.any()


def test_tie_without_detectors(mwpf):
    dem = stim.DetectorErrorModel("error(0.5) L0")
    result = ComplementaryGap(decoder="mwpf").compile(dem).compute(np.zeros((1, 0), dtype=bool))
    assert result.valid[0] and result.exact[0]
    assert result.preferred_sector[0] == result.gap[0] == 0


def test_native_solver_parameters_and_multibyte_input(mwpf, monkeypatch):
    dem = stim.DetectorErrorModel("error(0.2) D7 L0\nerror(0.1) D7")
    params = {"decoder_type": "SolverSerialJointSingleHair", "c": 20}
    config = DecoderConfig("mwpf", params=params)
    calls = []
    original = _mwpf.get_decoder

    def record(name, backend, **kwargs):
        calls.append((name, backend, kwargs))
        return original(name, backend=backend, **kwargs)

    monkeypatch.setattr(_mwpf, "get_decoder", record)
    model = ComplementaryGap(decoder=config).compile(dem)
    row = np.zeros((1, 8), dtype=np.uint8)
    row[0, 7] = 1
    assert model.compute(row).preferred_sector[0] == 1
    assert not model.compute(1 - row).valid[0]
    assert calls == [("mwpf", "cpu", params)]


@pytest.mark.parametrize("params", [
    {"cluster_node_limit": 0}, {"c": True}, {"c": 1, "cluster_node_limit": 2},
    {"cluster_node_limit": 2**63}, {"c": 2**63},
    {"decoder_type": "unknown"}, {"bp": True},
])
def test_unsupported_options_fail_before_solving(mwpf, params):
    config = DecoderConfig("mwpf", params=params)
    with pytest.raises(ValueError, match="cluster_node_limit|decoder_type"):
        ComplementaryGap(decoder=config).compile(stim.DetectorErrorModel("error(0.1) L0"))
