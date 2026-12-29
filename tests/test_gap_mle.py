"""Independent exhaustive checks of the constrained MLE optimizer."""

from itertools import product
from types import SimpleNamespace

import numpy as np
import pytest
import stim

from lightstim import Evaluation
from lightstim.evaluation import ComplementaryGap, GapRejection
from lightstim.simulation.decoder_backend import DecoderConfig, DecoderContext
from lightstim.simulation.decoder_backend.decoders import mle_ilp


def _reference(rows, footprints, priors):
    """Minimize the original signed costs over every possible fault set."""
    errors = np.array(list(product(range(2), repeat=len(priors))), dtype=np.uint8)
    events = (errors @ np.asarray(footprints, np.uint8)) & 1
    weights = errors @ np.log((1 - np.array(priors)) / priors)
    costs = np.full((len(rows), 2), np.inf)
    for i, row in enumerate(rows):
        for sector in (0, 1):
            mask = np.all(events[:, :-1] == row, axis=1) & (events[:, -1] == sector)
            costs[i, sector] = np.min(weights[mask], initial=np.inf)
    return costs


@pytest.mark.parametrize("params", [{}, {"max_cut_rounds": 0}, {"max_rpc_rounds": 0}])
def test_mle_sector_costs_match_exhaustive_projected_hypergraph(params):
    dem = stim.DetectorErrorModel("""
        error(0.05) D0 D1 ^ D2 D3 L3
        error(0.2) D0 D1 L0
        error(0.75) D0 L3
        error(0.12) D1 D2
        error(0.04) D2 L3
        error(0.02) D3 L3
        error(0.15) D0 D1 D3 L0
        detector D4
    """)
    # D3 is hidden. Two D0 D1 columns now coincide, and the L3-only
    # mechanism survives. L0 is irrelevant to this particular target.
    priors = [0.05, 0.2 * 0.85 + 0.8 * 0.15, 0.75, 0.12, 0.04, 0.02]
    footprints = [
        [1, 1, 1, 0, 1], [0, 1, 1, 0, 0], [0, 1, 0, 0, 1],
        [1, 0, 1, 0, 0], [1, 0, 0, 0, 1], [0, 0, 0, 0, 1],
    ]
    ids = [2, 0, 1, 4]
    rows = np.array(list(product(range(2), repeat=5)), dtype=np.uint8)
    original = rows.copy()
    expected = _reference(rows[:, ids], footprints, priors)
    decoder = DecoderConfig("mle-ilp", params=params)
    model = ComplementaryGap(3, decoder, ids).compile(dem)
    costs = model.solve_sectors(rows)
    np.testing.assert_allclose(costs.lower, expected, atol=1e-10)
    np.testing.assert_allclose(costs.upper, expected, atol=1e-10)
    np.testing.assert_array_equal(costs.feasible, np.isfinite(expected))
    np.testing.assert_array_equal(costs.exact, costs.feasible)
    result = model.compute(rows)
    valid = np.isfinite(expected).all(axis=1)
    np.testing.assert_array_equal(result.valid, valid)
    np.testing.assert_array_equal(result.exact, valid)
    np.testing.assert_allclose(result.gap[valid], np.abs(expected[valid, 1] - expected[valid, 0]))
    np.testing.assert_array_equal(result.preferred_sector[valid], expected[valid].argmin(axis=1))
    np.testing.assert_array_equal(rows, original)


@pytest.mark.parametrize("name", ["mle-ilp", "mle", "ilp"])
def test_mle_ties_infeasibility_repeated_rows_and_no_faults(name):
    gap = ComplementaryGap(decoder=name)
    model = gap.compile(stim.DetectorErrorModel("error(0.1) D0 L0"))
    costs = model.solve_sectors([[1], [0], [1]])
    assert costs.feasible.tolist() == [[False, True], [True, False], [False, True]]
    assert not model.compute([[1], [0]]).valid.any()
    no_errors = gap.compile(stim.DetectorErrorModel("logical_observable L0"))
    rows = np.zeros((2, 0), bool)
    assert no_errors.solve_sectors(rows).feasible.tolist() == [[True, False]] * 2
    assert not no_errors.compute(rows).valid.any()
    model = gap.compile(stim.DetectorErrorModel("error(0.5) L0"))
    result = model.compute(rows)
    assert result.valid.all() and result.exact.all() and not result.preferred_sector.any()
    assert result.gap.tolist() == [0, 0]
    assert model.compute(rows[:0]).gap.shape == (0,)


def test_mle_timeout_shares_one_deadline_across_sectors(monkeypatch):
    config = DecoderConfig("mle", params={"time_limit": 1, "max_cut_rounds": 0})
    model = ComplementaryGap(decoder=config).compile(stim.DetectorErrorModel("error(0.1) L0"))
    now = [0.0]
    monkeypatch.setattr(mle_ilp, "time", SimpleNamespace(monotonic=lambda: now[0]))
    limits = []
    original = mle_ilp.milp

    def timed(**kwargs):
        limits.append(kwargs["options"]["time_limit"])
        now[0] += 0.625 if len(limits) < 3 else 1.125
        return original(**kwargs)

    monkeypatch.setattr(mle_ilp, "milp", timed)
    result = model.compute(np.zeros((2, 0), bool))
    assert limits == [1, 0.375, 1]
    assert result.valid.tolist() == [True, False]
    assert result.exact.tolist() == [True, False]
    assert GapRejection(0).keep(result).tolist() == [True, False]


def test_mle_config_rejects_unknown_options_and_respects_prior_caps():
    dem = stim.DetectorErrorModel("error(0.4) L0")
    config = DecoderConfig("ilp", params={"max_prior": 0.2})
    model = ComplementaryGap(decoder=config).compile(dem)
    assert model.compute(np.zeros((1, 0), bool)).gap[0] == pytest.approx(np.log(4))
    for params in ({"unknown": 1}, {"time_limit": -1}, {"max_prior": 0.7}):
        request = ComplementaryGap(decoder=DecoderConfig("ilp", params=params))
        with pytest.raises(ValueError):
            request.compile(dem)


def test_mle_gap_uses_explicit_task_dem_and_keeps_repeat_parity():
    circuit = stim.Circuit("R 0 1\nM 0 1\nDETECTOR rec[-1]\nDETECTOR rec[-2]\nOBSERVABLE_INCLUDE(0) rec[-2]")
    dem = stim.DetectorErrorModel("""
        repeat 2 {
            error(0.1) D0 L0
            error(0.2) D0
            shift_detectors 1
        }
    """)
    context = DecoderContext(circuit, dem=dem)
    request = ComplementaryGap(decoder="mle")
    rows = np.array([[1, 1], [1, 0], [0, 1], [0, 0]])
    info = request.compile(context).compute(rows)
    assert info.exact.all()
    np.testing.assert_allclose(info.gap, np.log([9 / 4, 9 / 4, 9 / 4, 36]))
    assert not request.compile(circuit).compute(rows).valid.any()


def test_evaluation_mle_gap_and_independent_final_matching():
    circuit = stim.Circuit("""
        X_ERROR(0.2) 0
        X_ERROR(0.1) 1
        M 0 1
        DETECTOR rec[-1] rec[-2]
        TICK[live-boundary]
        OBSERVABLE_INCLUDE(0) rec[-2]
    """)
    det, obs = circuit.compile_detector_sampler(seed=57).sample(256, separate_observables=True)
    rule = GapRejection(2, gap=ComplementaryGap(decoder="mle-ilp"), require_exact=True)
    accepted = ~det[:, 0]
    result = Evaluation(circuit).run(
        shots=256, seed=57, decoder="pymatching", evaluation_mode="live", soft_postselection=rule,
    )
    assert 0 < result.metrics.accepted == accepted.sum() < 256
    assert result.metrics.errors == obs[accepted].sum()
