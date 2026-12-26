"""Conditional error rates and Wilson intervals across result consumers."""

from math import erf, sqrt

import numpy as np
import pandas as pd
import pytest
from scipy.stats import binomtest

from benchmarks._config import format_rate
from lightstim.protocols import tg_distillation
from lightstim.simulation.decoder_backend import SimulationStats
from lightstim.simulation.decoder_backend.progress import ProgressReporter, ProgressSnapshot

from .test_tg_distillation_accounting import _two_observable_circuit


pytestmark = pytest.mark.smoke


def _stats(errors, scored):
    return SimulationStats(
        shots=100, pre_decode_shots=50, post_selected_shots=scored,
        errors=errors, decoder="pymatching", seconds=1, json_metadata={},
    )


@pytest.mark.parametrize("errors", [0, 1, 7, 19, 20])
@pytest.mark.parametrize("z", [1.0, 1.96])
def test_wilson_interval_uses_only_scored_shots(errors, z):
    stats = _stats(errors, 20)
    expected = binomtest(errors, 20).proportion_ci(
        confidence_level=erf(z / sqrt(2)), method="wilson",
    )
    low, high = stats.ler_interval(z)
    assert (low, high) == pytest.approx((expected.low, expected.high))
    assert 0 <= low <= stats.logical_error_rate <= high <= 1
    assert stats.ler_error_bar(z) == pytest.approx((high - low) / 2)


@pytest.mark.parametrize("z", [-1, 0, np.inf, np.nan])
def test_invalid_wilson_critical_value(z):
    with pytest.raises(ValueError, match="finite and positive"):
        _stats(0, 10).ler_interval(z)


def test_progress_distinguishes_no_data_from_zero_errors():
    for scored in (0, 10):
        stats = _stats(0, scored)
        snapshot = ProgressSnapshot(100, scored, 0, 1, 100, 50)
        assert snapshot.ler == stats.logical_error_rate
        assert snapshot.ler_interval == stats.ler_interval()
        assert snapshot.ler_error_bar == stats.ler_error_bar()
        line = ProgressReporter._format_line(snapshot=snapshot, final=True)
        if scored:
            assert snapshot.ler == 0
            assert snapshot.ler_interval[0] == 0 < snapshot.ler_interval[1]
            assert "Wilson=[0.00e+00, " in line
        else:
            assert snapshot.ler is snapshot.ler_interval is snapshot.ler_error_bar is None
            assert "LER=undefined" in line
    assert format_rate(0) == "0.00e+00"
    assert format_rate(None) == format_rate(np.nan) == "undefined"


def test_plot_intervals_leave_missing_rows_unmeasured():
    pytest.importorskip("seaborn")
    from lightstim.plot import compute_error_bars

    frame = pd.DataFrame({"errors": [0, 0, 1], "post_selected_shots": [0, 10, 10]})
    result = compute_error_bars(frame, y_col="ler")
    assert result.loc[0, ["ler_low", "ler_high", "ler_err"]].isna().all()
    for i in (1, 2):
        stats = _stats(i - 1, 10)
        assert (result.loc[i, "ler_low"], result.loc[i, "ler_high"]) == stats.ler_interval()
        assert result.loc[i, "ler_err"] == stats.ler_error_bar()
    assert "ler_err" not in frame


def test_injection_benchmark_preserves_an_unscored_point(monkeypatch, tmp_path, capsys):
    from benchmarks.state_injection import run_state_injection as runner

    monkeypatch.setattr(runner.SimulationPipeline, "run", lambda *_: _stats(0, 0))
    meta = dict(mode="hybrid", inject_state="Z", injection_protocol="corner",
                post_select_mode="full_postselection", d=3, p=0.01)
    path = tmp_path / "results.csv"
    runner._run_tasks([(_two_observable_circuit(), meta)], runner.DecoderConfig("pymatching"),
                      max_shots=100, max_errors=10, num_workers=1, output_path=path)
    row = pd.read_csv(path).iloc[0]
    assert row["shots"] == 100 and row["post_selected_shots"] == 0
    assert pd.isna(row["logical_error_rate"])
    assert "LER=undefined" in capsys.readouterr().out


def test_transformed_tg_rejects_empty_targets_and_reports_all_discards(capsys):
    settings = dict(
        circuit=_two_observable_circuit(), magic_qubits=set(), p=0, p_injected=0,
        mode="injection", T=np.array([[0, 1], [1, 0]]), ps_indices=[],
        decoder_name="mle-ilp", decoder_params={"time_limit": 1e-12},
        max_shots=12, on_decode_failure="discard", num_workers=1,
    )
    with pytest.raises(ValueError, match="at least one target"):
        tg_distillation.run_simulation(**settings, target_indices=[])
    for bad in (np.eye(1), np.array([[0, 2], [1, 0]]), np.array([[0, 0], [1, 0]])):
        with pytest.raises(ValueError, match="T must|transformed target"):
            tg_distillation.run_simulation(**{**settings, "T": bad}, target_indices=[0])
    for invalid in (None, [-1], [1, 1], [2]):
        with pytest.raises(ValueError, match="ps_indices"):
            tg_distillation.run_simulation(**{**settings, "ps_indices": invalid}, target_indices=[0])
    with pytest.raises(ValueError, match="batch_size"):
        tg_distillation.run_simulation(**settings, target_indices=[0], batch_size=0)
    stats = tg_distillation.run_simulation(**settings, target_indices=[0])
    assert stats.shots == stats.pre_decode_shots == 12
    assert stats.post_selected_shots == stats.errors == 0
    assert stats.logical_error_rate is stats.ler_interval() is None
    assert "LER=undefined" in capsys.readouterr().out
