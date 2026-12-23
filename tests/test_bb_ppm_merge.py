"""Merge recorded BB PPM results of independent runs into one result file."""
import copy
import csv
import hashlib
import json

import jsonschema
import pytest

from benchmarks.logical_ops import plot_bb_ppm as plot
from benchmarks.logical_ops.merge_bb_ppm import main, merge_results

SCHEMA = plot.REFERENCE_DIR / "manifest.schema.json"


def published(folder, *, p, shots, converged_wrong=0, unconverged_wrong=0, unconverged_right=0, seed, change=None):
    """Write one run as bb_ppm_runner publishes it: a CSV, its manifest and the manifest of the samples."""
    manifest = json.loads(plot.BELL_REFERENCE_RESULTS.with_suffix(".manifest.json").read_text(encoding="utf-8"))
    wrong = converged_wrong + unconverged_wrong
    source = json.dumps(dict(p=p, shots=shots, sample_seed=seed, point_index=0)).encode()
    row = dict(p=p, shots=shots, logical_failures=wrong, nonconverged=unconverged_wrong + unconverged_right,
               converged_correct=shots - wrong - unconverged_right, converged_logical_failure=converged_wrong,
               unconverged_correct_observables=unconverged_right, unconverged_logical_failure=unconverged_wrong,
               sum_decode_cpu_seconds=shots / 4, source_manifest_sha256=hashlib.sha256(source).hexdigest(),
               decoder_manifest_sha256=hashlib.sha256(b"decoder" + source).hexdigest())
    row.update(plot._rates(shots, wrong, row["nonconverged"]))
    classes = dict(p=p, shots=shots, outcome_failures=wrong, converged_outcome_failure=converged_wrong,
                   unconverged_outcome_failure=unconverged_wrong, commuting_check_failures=0,
                   converged_commuting_check_failure=0, unconverged_commuting_check_failure=0,
                   outcome_and_commuting_check_failures=0)
    hashes = {key: row[key] for key in plot.HASH_FIELDS}
    manifest.update(status="complete", campaign_identity=hashlib.sha256(source + b"campaign").hexdigest(),
                    run_id=f"run-{seed}", requested_shots_by_p={str(p): shots}, rows=[row],
                    points=[dict(p=p, source_manifest="run/inputs.json", decoder_manifest="run/decoding.json", **hashes)],
                    updated_utc=f"2026-12-21T00:00:{seed % 60:02d}+00:00")
    manifest["scoring"]["counts"] = [classes]
    if change is not None:
        change(manifest)
    (folder / "run").mkdir(parents=True)
    (folder / "run/inputs.json").write_bytes(source)
    path = folder / "results.csv"
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=plot.CSV_FIELDS)
        writer.writeheader()
        writer.writerows(manifest["rows"])
    manifest["results_csv"] = dict(path="results.csv", sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    path.with_suffix(".manifest.json").write_text(json.dumps(manifest))
    return path


@pytest.fixture
def runs(tmp_path):
    """Two runs at p = 0.001 and one at p = 0.002."""
    return [published(tmp_path / "a", p=.001, shots=1000, converged_wrong=1, unconverged_wrong=2, seed=11),
            published(tmp_path / "b", p=.002, shots=500, converged_wrong=4, seed=12),
            published(tmp_path / "c", p=.001, shots=3000, unconverged_wrong=3, unconverged_right=1, seed=13)]


def test_runs_of_one_noise_point_become_one_row(runs, tmp_path):
    data = merge_results(runs, tmp_path / "merged.csv")
    low, high = data["results"]
    assert [low[key] for key in plot.COUNT_FIELDS] == [4000, 6, 6, 3993, 1, 1, 5]
    assert low["ler"] == 6 / 4000 and low["sum_decode_cpu_seconds"] == 1000
    # The interval is that of the pooled counts, not an average over runs.
    assert low["ler_95_exact_two_sided_high"] == pytest.approx(
        plot._rates(4000, 6, 6)["ler_95_exact_two_sided_high"], rel=1e-12)
    assert data["requested_shots_by_p"] == {.001: 4000, .002: 500} and data["status"] == "complete"
    assert data["failure_classes"][.001]["outcome_failures"] == 6
    assert data["failure_classes"][.001]["unconverged_outcome_failure"] == 5
    # The manifest keeps the seed and the counts of every run, and no path of the machine that ran it.
    points = data["manifest"]["points"]
    assert [(point["p"], point["seed"], point["shots"], point["logical_failures"]) for point in points] == [
        (.001, 11, 1000, 3), (.001, 13, 3000, 3), (.002, 12, 500, 4)]
    assert not {"source_manifest", "decoder_manifest"} & set().union(*points)
    assert not {"campaign_identity", "run_id"} & set(data["manifest"])
    # A point of one run keeps the hashes of its run; a merged point hashes the list of its runs' hashes.
    single = json.loads(runs[1].with_suffix(".manifest.json").read_text())["rows"][0]
    listed = "".join(point["source_manifest_sha256"] + "\n" for point in points[:2])
    assert high == single
    assert low["source_manifest_sha256"] == hashlib.sha256(listed.encode()).hexdigest()
    jsonschema.Draft202012Validator(json.loads(SCHEMA.read_text(encoding="utf-8"))).validate(data["manifest"])


def test_merged_files_do_not_depend_on_the_order_of_the_runs(runs, tmp_path, capsys):
    main([*map(str, runs), "--output", str(tmp_path / "one.csv")])
    assert "1 × 10⁻³" in capsys.readouterr().out
    merge_results(runs[::-1], tmp_path / "two.csv")
    assert (tmp_path / "one.csv").read_bytes() == (tmp_path / "two.csv").read_bytes()
    one, two = (json.loads((tmp_path / f"{name}.manifest.json").read_text()) for name in ("one", "two"))
    assert one.pop("results_csv")["sha256"] == two.pop("results_csv")["sha256"] and one == two


def test_runs_that_do_not_belong_together_are_refused(runs, tmp_path):
    other = tmp_path / "other"
    refused = {
        # The same seed at the same noise point: the shorter run repeats samples of the longer one.
        "same samples": published(other / "seed", p=.001, shots=200, seed=11),
        "decoder": published(other / "decoder", p=.001, shots=200, seed=21,
                             change=lambda m: m["decoder"]["parameters"].update(num_sets=1)),
        "experiment": published(other / "rounds", p=.001, shots=200, seed=22,
                                change=lambda m: m["experiment"].update(rounds=9)),
        "complete": published(other / "partial", p=.001, shots=200, seed=23,
                              change=lambda m: (m.update(status="partial"), m["requested_shots_by_p"].update({"0.004": 5}))),
    }
    for match, path in refused.items():
        with pytest.raises(ValueError, match=match):
            merge_results([*runs, path], tmp_path / "merged.csv")
    changed = published(other / "samples", p=.001, shots=200, seed=24)
    (changed.parent / "run/inputs.json").write_text("{}")
    with pytest.raises(ValueError, match="SHA256"):
        merge_results([*runs, changed], tmp_path / "merged.csv")
    assert not (tmp_path / "merged.csv").exists() and not (tmp_path / "merged.manifest.json").exists()
    merge_results(runs, tmp_path / "merged.csv")
    with pytest.raises(FileExistsError):
        merge_results(runs, tmp_path / "merged.csv")
    with pytest.raises(ValueError, match="merge the runs"):
        merge_results([tmp_path / "merged.csv", runs[0]], tmp_path / "again.csv")


def test_reader_checks_merged_rows_against_their_runs(runs, tmp_path):
    merge_results(runs, tmp_path / "merged.csv")
    path = tmp_path / "merged.manifest.json"
    manifest = json.loads(path.read_text())
    for change in (
        lambda points: points[0].update(logical_failures=2, converged_logical_failure=0, converged_correct=998),
        lambda points: points[1].update(seed=11),
        lambda points: points[1].update(source_manifest_sha256="0" * 64),
        lambda points: points[0].pop("nonconverged"),
        lambda points: points.pop(1),
        lambda points: points.append(dict(points[2], p=.004)),
    ):
        broken = copy.deepcopy(manifest)
        change(broken["points"])
        path.write_text(json.dumps(broken))
        with pytest.raises(ValueError, match="runs"):
            plot.read_results(path)
