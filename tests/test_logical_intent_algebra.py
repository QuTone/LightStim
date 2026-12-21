"""Compare logical fidelities against dense Hilbert-space projections."""

from functools import reduce
from itertools import combinations, product

import numpy as np
import pytest

from lightstim.evaluation import LogicalIntent


pytestmark = pytest.mark.smoke

_PAULIS = {
    "I": np.eye(2),
    "X": np.array([[0, 1], [1, 0]]),
    "Y": np.array([[0, -1j], [1j, 0]]),
    "Z": np.diag([1, -1]),
}


def _random_state(width):
    rng = np.random.default_rng(175)
    amplitudes = rng.normal(size=(2, 2**width, 3))
    matrix = amplitudes[0] + 1j * amplitudes[1]
    rho = matrix @ matrix.conj().T
    return rho / np.trace(rho)


def _expectations(rho, words):
    return {
        word: float(np.trace(rho @ reduce(np.kron, map(_PAULIS.get, word))).real)
        for word in words
    }


@pytest.mark.parametrize("scope, groups", [
    (None, [(0,), (1,), (2,), (3,)]),
    ("individual", [(0,), (1,), (2,), (3,)]),
    (2, list(combinations(range(4), 2))),
    ([(0, 3), (1, 2, 3)], [(0, 3), (1, 2, 3)]),
    ("joint", [(0, 1, 2, 3)]),
])
def test_correlated_state_product_fidelity(scope, groups):
    intent = LogicalIntent(target={"product": ["+Y", "+Y", "T", "T_DAG"]})
    kwargs = {} if scope is None else {"scope": scope}
    expected_words = set()
    for group in groups:
        axes = [s if i in group else "I" for i, s in enumerate(("IY", "IY", "IXY", "IXY"))]
        expected_words.update(map("".join, product(*axes)))
    expected_words.remove("IIII")
    words = intent.required_paulis(**kwargs)
    assert set(words) == expected_words and len(words) == len(expected_words)

    rho = _random_state(4)
    results = intent.fidelity(expectations=_expectations(rho, words), **kwargs)
    assert sorted(r.positions for r in results) == sorted(groups)
    phases = np.exp(1j * np.pi * np.array([2, 2, 1, -1]) / 4)
    vectors = [np.array([1, phase]) / np.sqrt(2) for phase in phases]
    for result in results:
        projectors = [np.outer(v, v.conj()) if i in result.positions else np.eye(2)
                      for i, v in enumerate(vectors)]
        expected = np.trace(rho @ reduce(np.kron, projectors)).real
        assert result.fidelity == pytest.approx(expected, abs=1e-12)
        assert result.infidelity == pytest.approx(1 - expected, abs=1e-12)
        assert not result.missing_paulis


def test_missing_correlation_only_affects_the_subset_that_uses_it():
    intent = LogicalIntent(target={"product": ["+Y", "+Y", "T", "T_DAG"]})
    scope = [(0, 1), (2, 3)]
    expectations = _expectations(_random_state(4), intent.required_paulis(scope=scope))
    del expectations["IIXY"]
    results = intent.fidelity(expectations=expectations, scope=scope)
    known, unknown = sorted(results, key=lambda r: r.positions)
    assert known.fidelity is not None and not known.missing_paulis
    assert unknown.fidelity is None and unknown.infidelity is None
    assert tuple(unknown.missing_paulis) == ("IIXY",)


@pytest.mark.parametrize("generators, amplitudes", [
    (["+XX", "+ZZ"], [1, 0, 0, 1]),  # XX times ZZ is -YY.
    (["-XX", "+ZZ"], [1, 0, 0, -1]),
    (["+XZ", "+ZX"], [1, 1, 1, -1]),
])
def test_signed_stabilizer_fidelity(generators, amplitudes):
    intent = LogicalIntent(target={"stabilizers": generators})
    words = intent.required_paulis()
    assert set(words) == {generators[0][1:], generators[1][1:], "YY"}
    rho = _random_state(2)
    state = np.array(amplitudes) / np.linalg.norm(amplitudes)
    result, = intent.fidelity(expectations=_expectations(rho, words))
    assert result.positions == (0, 1)
    assert result.fidelity == pytest.approx(np.vdot(state, rho @ state).real, abs=1e-12)
