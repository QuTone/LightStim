"""Contract tests for sector costs, certified gaps and independent recovery."""

from itertools import product

import numpy as np
import pytest
import stim

from lightstim.evaluation import ComplementaryGap, GapRejection
from lightstim.simulation.complementary_gap import compute_gap
from lightstim.simulation.decoder_backend import (
    DecoderConfig,
    DecoderContext,
    DecodeResult,
    SectorResult,
    SimulationPipeline,
    compile_decoder,
    compile_sector_solver,
    get_decoder,
    list_sector_solvers,
    register_decoder,
    registry,
)


def test_gap_from_exact_bounded_overlapping_and_unavailable_costs():
    lower = np.array([[1, 3], [4, 0], [2, 0], [3, 4], [2, 2], [1, 2], [1, np.inf]])
    upper = np.array([[1, 3], [5, 1], [4, 2], [6, 5], [2, 2], [2, 6], [1, np.inf]])
    feasible = np.isfinite(upper)
    sectors = SectorResult(lower, upper, feasible, feasible & (lower == upper))
    info = compute_gap(sectors)
    assert info.values is info.gap
    assert info.gap.tolist() == [2, 3, 0, 0, 0, 0, 0]
    assert info.preferred_sector.tolist() == [0, 1, 0, 0, 0, 0, 0]
    assert info.valid.tolist() == [True, True, False, False, True, False, False]
    assert info.exact.tolist() == [True, False, False, False, True, False, False]
    assert GapRejection(2).keep(info).tolist() == [True, True, False, False, False, False, False]
    assert GapRejection(2, require_exact=True).keep(info).sum() == 1


def test_bad_sector_intervals_cannot_produce_a_certificate():
    flags = np.ones((1, 2), bool)
    costs = np.ones((1, 2))
    for wrong in (np.ones(2), np.ones((2, 2)), np.ones((1, 1))):
        with pytest.raises(ValueError):
            SectorResult(costs, wrong, flags, flags)
    with pytest.raises(ValueError):
        SectorResult(costs, costs, costs, flags)
    with pytest.raises(ValueError):
        SectorResult(costs + 1, costs, flags, ~flags)
    with pytest.raises(ValueError):
        SectorResult(costs, costs + 1, flags, flags)
    with pytest.raises(ValueError):
        SectorResult(costs, costs, ~flags, flags)
    with pytest.raises(ValueError):
        SectorResult(costs, costs * np.nan, flags, ~flags)


class _ZeroDecoder:
    def compile(self, context):
        return self

    def decode_batch(self, rows):
        return DecodeResult(np.zeros((len(rows), 1), np.uint8))


class _ProjectedSolver:
    """Only sees projected inputs, even when used inside a spawned worker."""

    def __init__(self, context, config):
        assert context.circuit is None
        assert context.num_detectors == 1 and context.num_observables == 1
        assert config.params == {"penalty": 2}
        self.penalty = config.params["penalty"]

    def solve_sectors(self, rows):
        assert rows.shape[1] == 1 and rows.dtype == np.uint8 and rows.flags.c_contiguous
        return SectorResult.from_costs(np.column_stack((rows[:, 0], np.full(len(rows), self.penalty))))


@pytest.fixture
def registered(monkeypatch):
    list_sector_solvers()  # Load built-ins before temporarily isolating the registry.
    monkeypatch.setattr(registry, "_decoder_registry", registry._decoder_registry.copy())
    monkeypatch.setattr(registry, "_ALIASES", registry._ALIASES.copy())
    register_decoder("probe", _ZeroDecoder, aliases=["probe-alias"], sector_solver=_ProjectedSolver)
    return DecoderConfig("Probe-Alias", params={"penalty": 2})


def test_user_solver_projection_registration_replacement_and_results(registered):
    assert {"probe", "mle-ilp", "pymatching"} <= set(list_sector_solvers())
    assert "probe-alias" not in list_sector_solvers()
    request = ComplementaryGap(2, decoder=registered, detector_indices=[1])
    registered.params["penalty"] = 10
    context = DecoderContext(dem=stim.DetectorErrorModel("error(0.2) D1 L2"))
    solver = request.compile(context)
    assert solver.compute([[10, 0], [9, 1]]).gap.tolist() == [2, 1]
    assert solver.solve_sectors([[0, 1]]).upper.tolist() == [[1, 2]]
    assert solver.solve_sectors(np.empty((0, 2), bool)).upper.shape == (0, 2)
    with pytest.raises(ValueError, match="binary"):
        solver.compute([[0, 10]])
    register_decoder("probe", _ZeroDecoder, aliases=["probe-alias"])
    with pytest.raises(ValueError, match="sector"):
        ComplementaryGap(decoder="probe-alias")
    assert "probe" not in list_sector_solvers()


def test_worker_restores_a_runtime_gap_solver_independently_of_recovery(registered):
    circuit = stim.Circuit("X_ERROR(0.3) 0\nM 0\nDETECTOR rec[-1]\nOBSERVABLE_INCLUDE(0) rec[-1]")
    rule = GapRejection(2, gap=ComplementaryGap(decoder=registered))
    stats = SimulationPipeline(
        DecoderConfig("mwpm"), soft_postselection=rule, num_workers=2,
        max_shots=256, max_errors=256, batch_size=32, print_progress=False,
    ).run(circuit)
    assert stats.shots == 256 and 0 < stats.pre_decode_shots < 256 and stats.errors == 0


def test_native_decode_opt_in_confidence_does_not_change_recovery_or_sinter():
    context = DecoderContext(dem=stim.DetectorErrorModel("error(0.2) D0 L0\nerror(0.1) D0"))
    recovery = _ZeroDecoder()
    rows = np.array([[1], [0], [1]], np.uint8)
    assert compile_decoder(recovery, context).decode_batch(rows).confidence is None
    model = compile_decoder(recovery, context, confidence=ComplementaryGap(decoder="mle"))
    result = model.decode_batch(rows)
    assert result.predictions.tolist() == [[0], [0], [0]]
    assert result.confidence.preferred_sector.tolist() == [1, 0, 1]
    np.testing.assert_allclose(result.confidence.values, np.log([9 / 4, 36, 9 / 4]))
    assert model.decode_batch(rows[:0]).confidence.valid.shape == (0,)
    np.testing.assert_array_equal(rows, [[1], [0], [1]])


def test_mwpm_exposes_both_costs_for_all_syndromes():
    dem = stim.DetectorErrorModel("error(0.1) D0\nerror(0.2) D0 L0\ndetector D1")
    solver = compile_sector_solver("mwpm", DecoderContext(dem=dem))
    rows = np.array(list(product(range(2), repeat=2)), np.uint8)
    result = solver.solve_sectors(rows)
    np.testing.assert_allclose(result.lower[[0, 2]], np.log([[1, 36], [9, 4]]), atol=1e-6)
    np.testing.assert_array_equal(result.feasible, [[True] * 2, [False] * 2] * 2)
    np.testing.assert_array_equal(result.exact, result.feasible)
    np.testing.assert_array_equal(result.upper, result.lower)
    decoder = get_decoder("mwpm")
    observed = compile_decoder(decoder, DecoderContext(dem=dem)).decode_batch(rows[[0, 2]])
    assert observed.predictions.shape == (2, 1)


def test_metric_is_compiled_once_and_cannot_modify_recovery_input():
    from types import SimpleNamespace

    from lightstim.simulation.confidence import threshold

    context = DecoderContext(dem=stim.DetectorErrorModel("error(0.2) D0 L0"))

    class DetectorCount:
        def compile(self, model):
            assert model is context
            self.compiles += 1
            return self

        def compute(self, rows):
            values = rows.sum(axis=1)
            rows[:] = 0
            return SimpleNamespace(values=values, valid=np.ones(len(rows), bool), exact=np.ones(len(rows), bool))

    metric = DetectorCount()
    metric.compiles = 0
    solver = compile_decoder(get_decoder("mwpm"), context, confidence=metric)
    rows = np.array([[1], [0], [1]], np.uint8)
    for size in (1, 3):
        result = solver.decode_batch(rows[:size])
        np.testing.assert_array_equal(result.predictions, rows[:size])
        np.testing.assert_array_equal(threshold(result.confidence, 1), rows[:size, 0])
    assert metric.compiles == 1 and rows.sum() == 2
    metric.compute = lambda rows: SimpleNamespace(values=np.zeros(1))
    with pytest.raises(ValueError, match="per shot"):
        solver.decode_batch(rows)


def test_mwpf_single_possible_sector_has_a_cost_but_no_gap():
    pytest.importorskip("mwpf.sinter_decoders")
    model = ComplementaryGap(decoder="mwpf").compile(stim.DetectorErrorModel("error(0.2) D0 L0"))
    costs = model.solve_sectors([[1], [0], [1]])
    assert costs.feasible.tolist() == [[False, True], [True, False], [False, True]]
    np.testing.assert_allclose(costs.upper[costs.feasible], [np.log(4), 0, np.log(4)])
    assert not compute_gap(costs).valid.any()


def test_registered_solver_cannot_return_wrong_row_count(registered, monkeypatch):
    model = ComplementaryGap(decoder=registered, detector_indices=[0]).compile(
        stim.DetectorErrorModel("error(0.2) D0 L0")
    )
    monkeypatch.setattr(_ProjectedSolver, "solve_sectors", lambda *args: SectorResult.from_costs([[0, 1]]))
    with pytest.raises(ValueError, match="per shot"):
        model.compute([[0], [1]])
    monkeypatch.setattr(_ProjectedSolver, "solve_sectors", lambda *args: np.ones((1, 2)))
    with pytest.raises(TypeError, match="SectorResult"):
        model.compute([[0]])
