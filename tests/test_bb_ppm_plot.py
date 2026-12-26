"""Validate recorded scientific statistics and portable BB PPM plotting."""
import contextlib
import copy
import csv
import hashlib
import io
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
from types import SimpleNamespace

import jsonschema
import pytest

from benchmarks.logical_ops import plot_bb_ppm as plot

SCHEMA = plot.REFERENCE_DIR / "manifest.schema.json"
NOTEBOOK = Path(__file__).resolve().parents[1] / "notebooks/LogicalOps/logical_PPM_BB_code.ipynb"


@pytest.fixture
def portable_results(tmp_path):
    """A copy of the recorded results outside the repository."""
    shutil.copyfile(plot.BELL_REFERENCE_RESULTS, tmp_path / "results.csv")
    shutil.copyfile(plot.BELL_REFERENCE_RESULTS.with_suffix(".manifest.json"), tmp_path / "manifest.json")
    return tmp_path / "results.csv"


def rewrite(path, *, change_rows=None, change_manifest=None):
    manifest_path = path.with_name("manifest.json")
    manifest = json.loads(manifest_path.read_text())
    if change_rows is not None:
        change_rows(manifest["rows"])
        with path.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=plot.CSV_FIELDS)
            writer.writeheader()
            writer.writerows(manifest["rows"])
        manifest["results_csv"]["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    if change_manifest is not None:
        change_manifest(manifest)
    manifest_path.write_text(json.dumps(manifest))


def list_the_rows_as_one_run(manifest):
    """Write ``points`` and the failure classes for the present rows, as bb_ppm_runner does for a single run."""
    rows = {row["p"]: row for row in manifest["rows"]}
    manifest["points"] = [dict(p=p, source_manifest="run/inputs.json", decoder_manifest="run/decoding.json",
                               **{key: row[key] for key in plot.HASH_FIELDS}) for p, row in rows.items()]
    manifest["scoring"]["counts"] = [entry for entry in manifest["scoring"]["counts"] if entry["p"] in rows]
    for entry in manifest["scoring"]["counts"]:
        if rows[entry["p"]]["logical_failures"] == 0:
            entry.update({key: 0 for key in entry if key not in ("p", "shots")})


@pytest.fixture
def zero_first_point_results(portable_results):
    """Exercise zero-count plotting independently of the recorded sample draw."""
    def zero_first(rows):
        n = rows[0]["shots"]
        rows[0].update(logical_failures=0, nonconverged=0, converged_correct=n,
                       converged_logical_failure=0, unconverged_correct_observables=0,
                       unconverged_logical_failure=0, ler=0.0, nonconvergence_rate=0.0,
                       ler_95_exact_two_sided_low=0.0,
                       ler_95_exact_two_sided_high=1 - .025 ** (1 / n),
                       ler_95_one_sided_upper=1 - .05 ** (1 / n))
    rewrite(portable_results, change_rows=zero_first, change_manifest=list_the_rows_as_one_run)
    return portable_results


def test_recorded_results_are_portable_and_exact(portable_results):
    data = plot.read_results(portable_results)
    # Noise point, shots, failures, and the failures on shots where Relay-BP did not converge.
    assert [(row["p"], row["shots"], row["logical_failures"], row["unconverged_logical_failure"])
            for row in data["results"]] == [
        (.001, 1_500_000, 26, 23), (.002, 40_000, 29, 8), (.003, 3_000, 39, 4), (.004, 1_000, 67, 13)]
    assert data["manifest"]["raw_shots_in_repository"] is False
    assert "/home/" not in json.dumps(data["manifest"])
    assert plot.read_results(portable_results.with_name("manifest.json")) == data


def test_failure_classes_are_read_and_checked(portable_results):
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    recorded = portable_results.with_name("manifest.json").read_text()
    data = plot.read_results(portable_results)
    assert data["failure_classes"][.002]["outcome_failures"] == 13
    table = plot.result_table(data)
    assert list(table["Outcome failures"]) == [8, 13, 11, 24]
    assert list(table["Commuting-check failures"]) == [26, 20, 30, 52]
    figure = plot.create_figure(data)
    figure.set_dpi(100)  # An 8-inch figure at 800 px.
    canvas = FigureCanvasAgg(figure)
    canvas.draw()
    caption, = figure.texts
    assert "The reported bit is one of the checks." in caption.get_text()
    bounds = caption.get_window_extent(canvas.get_renderer())
    assert figure.bbox.contains(*bounds.min) and figure.bbox.contains(*bounds.max)
    for change in (
        lambda m: m["scoring"]["counts"][0].update(commuting_check_failures=27, unconverged_commuting_check_failure=24),
        lambda m: m["scoring"]["counts"][0].update(outcome_failures=5),
        lambda m: m["scoring"]["counts"][0].update(converged_outcome_failure=4, unconverged_outcome_failure=4),
        lambda m: m["scoring"]["counts"][0].update(outcome_and_commuting_check_failures=7),
        lambda m: m["scoring"]["counts"][2].update(shots=1),
        lambda m: m["scoring"]["counts"].pop(),
        lambda m: m["scoring"].update(benchmark="other"),
        lambda m: [entry.pop("outcome_failures") for entry in m["scoring"]["counts"]],
        lambda m: m.pop("scoring"),
    ):
        portable_results.with_name("manifest.json").write_text(recorded)
        rewrite(portable_results, change_manifest=change)
        with pytest.raises(ValueError, match="scor|Failure-class"):
            plot.read_results(portable_results)


@pytest.mark.parametrize("change,match", [
    (lambda experiment: experiment.pop("benchmark"), "identity is incomplete"),
    (lambda experiment: experiment.update(benchmark="other"), "identity: benchmark"),
])
def test_results_of_another_benchmark_are_refused(portable_results, change, match):
    """A failure means something else there, so its counts must not be shown as these."""
    rewrite(portable_results, change_manifest=lambda manifest: change(manifest["experiment"]))
    with pytest.raises(ValueError, match=match):
        plot.read_results(portable_results)


def test_reference_manifests_validate_against_the_schema():
    manifests = sorted(plot.REFERENCE_DIR.glob("*/*.manifest.json"))
    assert plot.BELL_REFERENCE_RESULTS.with_suffix(".manifest.json") in manifests
    validator = jsonschema.Draft202012Validator(json.loads(SCHEMA.read_text(encoding="utf-8")))
    for path in manifests:
        validator.validate(json.loads(path.read_text(encoding="utf-8")))
        plot.read_results(path)


def test_schema_describes_the_scoring_block(portable_results):
    validator = jsonschema.Draft202012Validator(json.loads(SCHEMA.read_text(encoding="utf-8")))
    manifest = json.loads(portable_results.with_name("manifest.json").read_text())
    validator.validate(manifest)
    for change in (
        lambda m: m.pop("scoring"),
        lambda m: m["scoring"]["counts"][0].pop("unconverged_outcome_failure"),
        lambda m: m["scoring"]["counts"][0].pop("outcome_failures"),
        lambda m: m["scoring"]["counts"][0].update(commuting_check_failures=-1),
        lambda m: m["scoring"]["counts"][0].update(shots_with_a_reference=1),
        lambda m: m["scoring"].update(benchmark="other"),
        lambda m: m["scoring"].update(outcome_observables=[]),
        lambda m: m["scoring"].update(outcome_mask=[2] * 24),
        lambda m: m["experiment"].update(benchmark="other"),
        lambda m: m["experiment"].pop("benchmark"),
        lambda m: m["execution"].update(checkpoints="other"),
    ):
        broken = copy.deepcopy(manifest)
        change(broken)
        assert not validator.is_valid(broken)


def _printed_by(source, namespace):
    """What a notebook cell prints when it runs in ``namespace``."""
    output = io.StringIO()
    with contextlib.redirect_stdout(output):
        exec(source, namespace)
    return output.getvalue()


def test_published_notebook_prints_and_draws_the_recorded_results(monkeypatch):
    import matplotlib
    import matplotlib.pyplot as plt
    from lightstim.protocols.bb_ppm import BBPPMExperiment
    from tests.test_bb_ppm_reference import _case

    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    # The notebook is saved as one run from top to bottom. It prints lines, shows the circuit
    # diagram as SVG and the figure as PNG.
    code = [cell for cell in notebook["cells"] if cell["cell_type"] == "code"]
    assert [cell["execution_count"] for cell in code] == list(range(1, len(code) + 1))
    outputs = [output for cell in code for output in cell["outputs"]]
    assert {output.get("name", output["output_type"]) for output in outputs} == {
        "stdout", "execute_result", "display_data"}
    assert {kind for output in outputs for kind in output.get("data", {})} == {
        "text/plain", "image/svg+xml", "image/png"}
    printed = ["".join("".join(output["text"]) for output in cell["outputs"] if output["output_type"] == "stream")
               for cell in code]
    printed = [text for text in printed if text]
    # The circuit built now and its noiseless shots.
    _, circuit, _ = _case("y1", BBPPMExperiment)
    assert printed[:2] == [
        f"{circuit.num_qubits} physical qubits, {circuit.num_ticks} ticks, {circuit.num_detectors} detectors, "
        f"{circuit.num_observables} observables\n",
        "p=0 silent: True\n",
    ]
    # The result cell prints and draws the recorded results: run it again on them.
    [ler_cell] = ["".join(cell["source"]) for cell in code if "plt.show()" in "".join(cell["source"])]
    results = plot.read_results(plot.BELL_REFERENCE_RESULTS)
    monkeypatch.setattr(plt, "show", lambda: None)
    with matplotlib.rc_context():
        assert printed[2:] == [_printed_by(ler_cell, {"results": results})]
        figure = plt.gcf()
        [ax] = figure.axes
        rows = sorted(results["results"], key=lambda row: row["p"])
        p_values = [row["p"] for row in rows]
        # One curve on log-log axes, one point per noise point, and no error bars.
        assert (ax.get_xscale(), ax.get_yscale()) == ("log", "log") and not ax.containers
        [line] = ax.get_lines()
        assert list(line.get_xdata()) == p_values
        assert list(line.get_ydata()) == [row["ler"] for row in rows]
        assert list(ax.get_xticks()) == p_values
        plt.close(figure)
    # Each printed row holds the rate and the counts of its noise point.
    table = printed[2].splitlines()[2:]
    assert [line.split()[:2] for line in table] == [[f"{row['p']:.0e}", f"{row['ler']:.3e}"] for row in rows]
    assert [f"({row['logical_failures']} / {row['shots']:,})" in line for row, line in zip(rows, table)] == [True] * len(rows)


def test_result_cell_checks_the_recorded_results_against_the_circuit_it_builds(monkeypatch):
    """Run the cell that reads the results, with an experiment and a reader that only take notes."""
    import lightstim.protocols.bb_ppm as protocol
    from benchmarks.logical_ops.bb_ppm_runner import compiled_plan_sha256
    from tests.test_bb_ppm_reference import _case

    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    [source] = ["".join(cell["source"]) for cell in notebook["cells"]
                if cell["cell_type"] == "code" and "BELL_REFERENCE_RESULTS" in "".join(cell["source"])]
    experiment, clean, _ = _case("y1")
    built, read = [], []
    monkeypatch.setattr(protocol, "BBPPMReferenceExperiment", lambda *args, **kwargs: built.append((args, kwargs))
                        or SimpleNamespace(plans=experiment.plans, build=lambda: clean))
    monkeypatch.setattr(plot, "read_results", lambda path, **checks: read.append((path, checks)) or path)
    exec(source, {"gross": "the code", "sequence": "the sequence", "ROUNDS": 10,
                  "INITIAL_BASIS": "X", "FINAL_BASIS": "X"})
    # The reference experiment of the notebook's measurement, and the recorded results of its circuit.
    assert built == [(("the code", "the sequence"), dict(rounds=10, initial_states="X", final_measure_states="X"))]
    assert read == [
        (plot.BELL_REFERENCE_RESULTS, dict(
            expected_plan_sha256=compiled_plan_sha256(experiment.plans),
            expected_experiment={"benchmark": "bell_reference",
                                 "clean_circuit_sha256": hashlib.sha256(str(clean).encode()).hexdigest()})),
    ]


def test_csv_digest_and_manifest_rows_are_both_verified(zero_first_point_results):
    portable_results = zero_first_point_results
    portable_results.write_bytes(portable_results.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="SHA256"):
        plot.read_results(portable_results)
    rewrite(portable_results, change_manifest=lambda m: m["results_csv"].update(
        sha256=hashlib.sha256(portable_results.read_bytes()).hexdigest()))
    rewrite(portable_results, change_manifest=lambda m: m["rows"][0].update(nonconverged=1))
    with pytest.raises(ValueError, match="recorded statistics"):
        plot.read_results(portable_results)


@pytest.mark.parametrize("change,match", [
    ({"logical_failures": 1}, "counts"),
    ({"nonconverged": 1}, "counts"),
    ({"ler_95_exact_two_sided_high": 0}, "confidence interval"),
    ({"ler_95_one_sided_upper": .5}, "confidence interval"),
    ({"sum_decode_cpu_seconds": -1}, "CPU"),
    ({"ler": float("nan")}, "finite"),
    ({"source_manifest_sha256": "bad"}, "SHA256"),
])
def test_invalid_statistics_rejected_even_when_rehashed(zero_first_point_results, change, match):
    portable_results = zero_first_point_results
    rewrite(portable_results, change_rows=lambda rows: rows[0].update(change))
    with pytest.raises(ValueError, match=match):
        plot.read_results(portable_results)


@pytest.mark.parametrize("kwargs", [
    {"expected_plan_sha256": "0"*64},
    {"decoder_params": {"alpha": 1}},
    {"shots_by_p": {.0001: 50, .0005: 50, .001: 50}},
    {"expected_experiment": {"target": "X2 Z7 X12"}},
    {"expected_experiment": {"rounds": 9}},
    {"expected_experiment": {"noise_model": "different"}},
    {"expected_experiment": {"initial_state": "Z"}},
    {"expected_experiment": {"final_basis": "Z"}},
])
def test_incompatible_experiment_rejected(portable_results, kwargs):
    with pytest.raises(ValueError):
        plot.read_results(portable_results, **kwargs)


def test_matching_configuration_accepts_tuple_interval(portable_results):
    data = plot.read_results(portable_results)
    params = copy.deepcopy(data["parameters"])
    params["gamma_dist_interval"] = tuple(params["gamma_dist_interval"])
    result = plot.read_results(portable_results,
        expected_plan_sha256=data["experiment"]["compiled_plan_sha256"],
        decoder_params=params, shots_by_p=data["requested_shots_by_p"],
        expected_experiment={"target": "Y1", "rounds": 10,
                             "initial_state": "X", "final_basis": "X"})
    assert result == data


def test_partial_run_does_not_invent_missing_points(portable_results):
    def stopped(manifest):
        list_the_rows_as_one_run(manifest)
        manifest["status"] = "partial"

    rewrite(portable_results, change_rows=lambda rows: rows.pop(), change_manifest=stopped)
    data = plot.read_results(portable_results,
                             shots_by_p={.001: 1_500_000, .002: 40_000, .003: 3_000, .004: 1_000})
    assert [row["p"] for row in data["results"]] == [.001, .002, .003]
    rewrite(portable_results, change_manifest=lambda m: m.update(status="complete"))
    with pytest.raises(ValueError, match="missing"):
        plot.read_results(portable_results)


def test_csv_sidecar_manifest_supported(portable_results):
    portable_results.with_name("manifest.json").rename(portable_results.with_suffix(".manifest.json"))
    assert len(plot.read_results(portable_results)["results"]) == 4


def test_connected_figure_preserves_zero_and_style(zero_first_point_results):
    import matplotlib as mpl

    portable_results = zero_first_point_results
    data = plot.read_results(portable_results)
    before = dict(mpl.rcParams)
    figure = plot.create_figure(data)
    assert dict(mpl.rcParams) == before
    assert len(figure.axes) == 1
    axes = figure.axes[0]
    points = axes.containers[0].lines[0]
    assert list(points.get_xdata()) == [.001, .002, .003, .004]
    assert list(points.get_ydata()) == [row["ler"] for row in data["results"]]
    assert points.get_ydata()[0] == 0
    assert points.get_linestyle() == "-"
    assert axes.get_yscale() == "linear"
    intervals = axes.containers[0].lines[2][0].get_segments()
    assert intervals[0][0][1] == 0
    assert intervals[0][1][1] == data["results"][0]["ler_95_exact_two_sided_high"]


@pytest.mark.parametrize("grid", ["recorded", "dense", "partial", "single"])
def test_linear_noise_axis_and_rendered_tick_spacing(grid):
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    data = plot.read_results()
    rows = data["results"]
    if grid == "dense":
        rows = [dict(rows[0], p=.0005 + i * 1e-6) for i in range(50)]
        data["requested_shots_by_p"] = {row["p"]: row["shots"] for row in rows}
    elif grid == "partial":
        rows = rows[:2]
        data["status"] = "partial"
    elif grid == "single":
        rows = rows[:1]
        data["requested_shots_by_p"] = {rows[0]["p"]: rows[0]["shots"]}
    data["results"] = rows

    figure = plot.create_figure(data)
    figure.set_dpi(100)  # The Notebook displays this 8-inch figure at 800 px.
    canvas = FigureCanvasAgg(figure)
    canvas.draw()
    assert len(figure.axes) == 1
    ax = figure.axes[0]
    assert ax.get_yscale() == "log"
    assert ax.get_xscale() == "linear"
    if grid == "recorded":
        assert ax.get_title() == "Gross Code Pauli Product Measurement"
        assert ax.get_xlabel() == "Physical Error Rate $p$"
        assert ax.get_ylabel() == "Logical Error Rate (LER)"
        assert ax.get_legend().get_texts()[0].get_text() == r"$\bar{Y}_{1}$"
        caption, = figure.texts
        assert "wrong logical check" in caption.get_text()
        assert "two-sided 95% Clopper–Pearson" in caption.get_text()
        bounds = caption.get_window_extent(canvas.get_renderer())
        assert figure.bbox.contains(*bounds.min) and figure.bbox.contains(*bounds.max)
        assert bounds.y1 < ax.xaxis.label.get_window_extent(canvas.get_renderer()).y0
    line, _, bars = ax.containers[0].lines
    assert list(line.get_xdata()) == [row["p"] for row in rows]
    assert list(line.get_ydata()) == [row["ler"] for row in rows]
    assert line.get_linestyle() == ("None" if grid == "partial" else "-")
    for row, segment in zip(rows, bars[0].get_segments()):
        assert segment[:, 1] == pytest.approx(
            [row["ler_95_exact_two_sided_low"], row["ler_95_exact_two_sided_high"]])

    left, right = ax.get_xlim()
    assert not ax.xaxis.get_offset_text().get_text()
    if grid == "recorded":
        assert [tick.label1.get_text() for tick in ax.xaxis.get_major_ticks()
                if left <= tick.get_loc() <= right] == [
            "1 × 10⁻³", "2 × 10⁻³", "3 × 10⁻³", "4 × 10⁻³",
        ]
    ticks = ax.xaxis.get_major_ticks() + ax.xaxis.get_minor_ticks()
    labels = [tick.label1.get_window_extent(canvas.get_renderer()) for tick in ticks
              if left <= tick.get_loc() <= right and tick.label1.get_visible()
              and tick.label1.get_text()]
    labels.sort(key=lambda box: box.x0)
    assert len(labels) >= 2
    assert all(left_box.x1 + 2 < right_box.x0 for left_box, right_box
               in zip(labels, labels[1:]))


def test_figures_do_not_need_seaborn():
    code = """
import sys
sys.modules['seaborn'] = None  # importing seaborn now raises ImportError
from benchmarks.logical_ops import plot_bb_ppm as plot
assert plot.create_figure(plot.read_results()).axes
try:
    import seaborn
except ImportError:
    pass
else:
    raise AssertionError('seaborn was importable in this check')
"""
    subprocess.run([sys.executable, "-c", code], check=True,
                   cwd=Path(__file__).resolve().parents[1])


def test_import_does_not_change_environment_or_import_science_backends():
    code = """
import os, sys
before = dict(os.environ)
from benchmarks.logical_ops import plot_bb_ppm
assert dict(os.environ) == before
assert not any(key in sys.modules for key in ('stim', 'relay_bp', 'matplotlib', 'IPython'))
"""
    subprocess.run([sys.executable, "-c", code], check=True,
                   cwd=Path(__file__).resolve().parents[1])
