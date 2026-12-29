#!/usr/bin/env bash
# Run the examples using only an installed distribution, outside the checkout.
set -euo pipefail
root=$PWD
temp=$(mktemp -d)
cd "$temp"
unset CLIFFT_PYTHON PYTHONPATH LIGHTSTIM_PAULI_BACKEND LIGHTSTIM_TRACKER_BACKEND

install() {
    python="$temp/$1/bin/python"
    "python$2" -m venv "$temp/$1"
    shift 2
    "$python" -m pip install "$@"
    "$python" -m pip check
}

memory() {
    "$python" -I "$root/examples/evaluation/memory.py"
}

true_t() {
    "$python" -I "$root/examples/evaluation/true_t.py"
}

# Install dependencies from the normal index. Require the exact tested wheel
# from just the selected index, even if a local pip cache contains LightStim.
if [[ $# -gt 0 ]]; then
    case "$1" in
        testpypi) index=https://test.pypi.org/simple/ ;;
        pypi) index=https://pypi.org/simple/ ;;
        *) exit 2 ;;
    esac
    wheel=("$root"/dist/*-cp312-*.whl)
    install index 3.12 "${wheel[0]}[clifft]"
    "$python" -m pip uninstall -y lightstim
    version=$(basename "$wheel" | cut -d- -f2)
    echo "lightstim==$version --hash=sha256:$(sha256sum "$wheel" | cut -d' ' -f1)" > pinned.txt
    "$python" -m pip --isolated install --no-cache-dir --no-deps --require-hashes \
        --only-binary=:all: --index-url "$index" -r pinned.txt
    "$python" -m pip check
    memory
    true_t
    exit 0
fi

for minor in 11 12 13; do
    wheel=("$root"/dist/*-cp3"$minor"-*.whl)
    install "core$minor" "3.$minor" "${wheel[0]}"
    "$python" -I -c '
from importlib.util import find_spec
from lightstim.utils.cpp import _gf2_rref_cpp, _pauli_backend_cpp
from lightstim.simulation.decoder_backend import list_sector_solvers
assert find_spec("sinter") is None
assert {"pymatching", "mle-ilp"} <= set(list_sector_solvers())
'
    LIGHTSTIM_PAULI_BACKEND=reference LIGHTSTIM_TRACKER_BACKEND=reference memory
    LIGHTSTIM_PAULI_BACKEND=native LIGHTSTIM_TRACKER_BACKEND=persistent memory
    if [[ "$minor" == 12 ]]; then
        "$python" -I "$root/examples/evaluation/stages.py"
        "$python" -m pip install "${wheel[0]}[clifft]"
        "$python" -m pip check
        true_t
    fi
done

wheel=("$root"/dist/*-cp311-*.whl)
install minimum 3.11 "${wheel[0]}[sinter]" PyMatching==2.3.1 stim==1.15.0 sinter==1.15.0
"$python" -I -c '
import sinter
from lightstim.simulation.decoder_backend import as_sinter_decoder, get_decoder
assert isinstance(as_sinter_decoder(get_decoder("mwpm")), sinter.Decoder)
'
memory
CC=/bin/false CXX=/bin/false install fallback 3.12 --no-cache-dir "$root"/dist/*.tar.gz
"$python" -I -c '
from importlib.util import find_spec
for module in ("_gf2_rref_cpp", "_pauli_backend_cpp"):
    assert find_spec("lightstim.utils.cpp." + module) is None
'
memory
