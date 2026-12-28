"""Merge recorded BB PPM results of independent runs into one result file, without sampling or decoding.

A noise point that was sampled in several runs, each with its own seed, gets one row with the sum of their
counts. Every run must be complete, have the same experiment, scoring and decoder settings, and draw its
samples from a stream of its own. ``points`` of the merged manifest keeps the seed and the counts of every
run, and plot_bb_ppm.read_results checks the rows against them. The manifests of the samples are read from
the run directories, so merge the results on the machine that holds these.

    python benchmarks/logical_ops/merge_bb_ppm.py run_a/results.csv run_b/results.csv --output merged.csv
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from benchmarks.logical_ops.plot_bb_ppm import (
    COUNT_FIELDS, CSV_FIELDS, HASH_FIELDS, _rates, _run_hash, _sha256, read_results, result_table,
)

# What the runs of one merged result share.
SHARED = ("schema_version", "kind", "raw_shots_in_repository", "experiment", "resources", "decoder",
          "sample_seed_policy", "no_outcome_based_stopping")


def _runs(path):
    """The runs of one published result, one per noise point, and its manifest."""
    path = Path(path)
    data = read_results(path)
    manifest = data["manifest"]
    if data["status"] != "complete":
        raise ValueError(f"Only complete results can be merged: {path}.")
    if any("source_manifest" not in point for point in manifest["points"]):
        raise ValueError(f"Already merged, merge the runs themselves: {path}.")
    runs = []
    for point in manifest["points"]:
        source = (path.parent / point["source_manifest"]).read_bytes()
        if _sha256(source) != point["source_manifest_sha256"]:
            raise ValueError(f"SHA256 of the sample manifest differs from the published result: {path}.")
        source = json.loads(source)
        [row] = [row for row in data["results"] if row["p"] == point["p"]]
        runs.append(dict(
            p=point["p"], seed=source["sample_seed"], point_index=source["point_index"],
            **{key: row[key] for key in (*COUNT_FIELDS, "sum_decode_cpu_seconds", *HASH_FIELDS)},
            campaign_identity=manifest["campaign_identity"], run_id=manifest["run_id"]))
    return runs, manifest


def merge_results(paths, output):
    """Write the merged CSV ``output`` and its manifest beside it; return them as ``read_results`` does."""
    output = Path(output)
    manifest_path = output.with_suffix(".manifest.json")
    if output.exists() or manifest_path.exists():
        raise FileExistsError(f"Choose another output, it exists: {output}")
    runs, manifests = [], []
    for path in paths:
        added, manifest = _runs(path)
        runs += added
        manifests.append(manifest)
    first = manifests[0]
    rules = {key: value for key, value in first["scoring"].items() if key != "counts"}
    for manifest in manifests:
        different = [key for key in SHARED if manifest.get(key) != first.get(key)]
        if {key: value for key, value in manifest["scoring"].items() if key != "counts"} != rules:
            different.append("scoring")
        if different:
            raise ValueError(f"The runs differ in {', '.join(different)}.")
    # SeedSequence([sample_seed, point_index, batch_index]) draws the samples of a batch.
    runs.sort(key=lambda run: (run["p"], run["seed"], run["point_index"]))
    if len({(run["p"], run["seed"], run["point_index"]) for run in runs}) != len(runs):
        raise ValueError("Two runs drew the same samples: same noise point, seed and point index.")
    rows, classes = [], []
    for p in sorted({run["p"] for run in runs}):
        group = [run for run in runs if run["p"] == p]
        row = dict(p=p, **{key: sum(run[key] for run in group) for key in COUNT_FIELDS})
        row.update(_rates(row["shots"], row["logical_failures"], row["nonconverged"]),
                   sum_decode_cpu_seconds=math.fsum(run["sum_decode_cpu_seconds"] for run in group),
                   **{key: _run_hash([run[key] for run in group]) for key in HASH_FIELDS})
        rows.append(row)
        counts = [entry for manifest in manifests for entry in manifest["scoring"]["counts"] if entry["p"] == p]
        classes.append(dict(p=p, **{key: sum(entry[key] for entry in counts) for key in counts[0] if key != "p"}))
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    merged = dict(
        {key: first[key] for key in SHARED}, status="complete",
        results_csv=dict(path=output.name, sha256=_sha256(output.read_bytes())),
        scoring=dict(rules, counts=classes),
        execution={key: value for key, value in first["execution"].items()
                   if all(manifest["execution"].get(key) == value for manifest in manifests)},
        requested_shots_by_p={str(row["p"]): row["shots"] for row in rows},
        points=runs, rows=rows, updated_utc=max(manifest["updated_utc"] for manifest in manifests))
    manifest_path.write_text(json.dumps(merged, indent=2) + "\n", encoding="utf-8")
    return read_results(output)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("results", type=Path, nargs="+", help="Results CSV files that run_bb_ppm.py published")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    print(result_table(merge_results(args.results, args.output)).to_string(index=False))


if __name__ == "__main__":
    main()
