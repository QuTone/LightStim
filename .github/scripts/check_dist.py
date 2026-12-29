"""Check the release inventory against the checkout and optionally a package index."""

import argparse
import hashlib
import json
from pathlib import Path
import tarfile
import time
import tomllib
from urllib.error import HTTPError
from urllib.request import urlopen
import zipfile

DIST = Path("dist")
CONFIG = tomllib.loads(Path("pyproject.toml").read_text())
PROJECT = CONFIG["project"]
VERSION = PROJECT["version"]
STEM = f"lightstim-{VERSION}"
INDEX = {"testpypi": "https://test.pypi.org", "pypi": "https://pypi.org"}
SOURCE_FILES = {
    "CITATION.cff", "CHANGELOG.md", "LICENSE", "MANIFEST.in", "PKG-INFO",
    "README.md", "pyproject.toml", "setup.cfg", "setup.py",
    "docs/pypi.md", "docs/getting_started.md", "docs/api/evaluation.md", "docs/api/simulation.md",
    "examples/config/lattice-surgery-cnot.json",
    "examples/config/rotated-surface-memory.json",
    "examples/evaluation/memory.py", "examples/evaluation/stages.py", "examples/evaluation/true_t.py",
    "third_party/stim/LICENSE", "third_party/color_encoders/LICENSE",
    "third_party/stim/src/stim/stabilizers/tableau.h",
}


def check_contents(files, *, wheel):
    prefix = f"{STEM}.dist-info/"
    allowed = ("lightstim/", prefix) if wheel else (
        "lightstim/", "lightstim.egg-info/", "third_party/stim/src/",
    )
    required = set() if wheel else SOURCE_FILES
    unexpected = {
        name for name in files
        if ".." in Path(name).parts or (name not in required and not name.startswith(allowed))
    }
    missing = required - files.keys()
    if missing or unexpected:
        raise ValueError(f"Unexpected files {unexpected}, missing files {missing}")
    for name in PROJECT["license-files"]:
        key = prefix + "licenses/" + name if wheel else name
        if files[key] != Path(name).read_bytes():
            raise ValueError(f"License mismatch in {key}")
    for package, names in CONFIG["tool"]["setuptools"]["package-data"].items():
        for name in names:
            key = package.replace(".", "/") + "/" + name
            if files[key] != Path(key).read_bytes():
                raise ValueError(f"Resource mismatch in {key}")
    if wheel:
        for module in ("_gf2_rref_cpp", "_pauli_backend_cpp"):
            if not any(p.startswith(f"lightstim/utils/cpp/{module}.") and p.endswith(".so") for p in files):
                raise ValueError(f"Missing native extension {module}")


def check_dist():
    if f'version: "{VERSION}"' not in Path("CITATION.cff").read_text().splitlines():
        raise ValueError("Update CITATION.cff to match the package version")
    names = {p.name for p in DIST.iterdir()}
    sdist = f"{STEM}.tar.gz"
    if len(names) != 4 or sdist not in names:
        raise ValueError(f"Expected one sdist and three wheels, found {names}")
    for abi in ("cp311", "cp312", "cp313"):
        if not any(p.startswith(f"{STEM}-{abi}-{abi}-manylinux") and p.endswith("_x86_64.whl")
                   for p in names):
            raise ValueError(f"Expected a manylinux x86-64 wheel for {abi}")
    hashes = {}
    for name in sorted(names):
        path = DIST / name
        hashes[name] = hashlib.sha256(path.read_bytes()).hexdigest()
        print(hashes[name], name)
        if name == sdist:
            with tarfile.open(path) as archive:
                files = {}
                for entry in archive:
                    if entry.isdir():
                        continue
                    if not entry.isfile() or not entry.name.startswith(f"{STEM}/"):
                        raise ValueError(f"Invalid sdist entry {entry.name}")
                    files[entry.name.split("/", 1)[1]] = archive.extractfile(entry).read()
                check_contents(files, wheel=False)
        else:
            with zipfile.ZipFile(path) as archive:
                check_contents({p: archive.read(p) for p in archive.namelist()}, wheel=True)
    return hashes


def verify_index(index, hashes):
    url = f"{INDEX[index]}/pypi/lightstim/{VERSION}/json"
    for attempt in range(12):
        try:
            with urlopen(url, timeout=15) as response:
                files = json.load(response)["urls"]
        except HTTPError as error:
            if error.code != 404:
                raise
            files = []
        published = {f["filename"]: f["digests"]["sha256"] for f in files}
        if any(f["yanked"] for f in files) or not published.items() <= hashes.items():
            raise ValueError(f"Yanked or unexpected file or hash on {index}")
        if published == hashes:
            return
        if attempt < 11:
            time.sleep(10)
    raise ValueError(f"Incomplete release on {index}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", choices=INDEX)
    args = parser.parse_args()
    hashes = check_dist()
    if args.index:
        verify_index(args.index, hashes)
