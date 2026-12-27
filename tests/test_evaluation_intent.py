"""State declarations, Pauli requirements and the existing evaluation path."""

import pytest
import stim

from lightstim.evaluation import Evaluation, LogicalIntent, StateFidelity


pytestmark = pytest.mark.smoke


def test_declaring_a_target_preserves_record_selection_and_error_counts():
    circuit = stim.Circuit("""
        R 0 1
        TICK[handoff]
        X_ERROR(1) 1
        M 0 1
        DETECTOR[post-select] rec[-2]
        OBSERVABLE_INCLUDE(0) rec[-1]
    """)
    plain = Evaluation(circuit)
    settings = {"target": "+Z", "delivery_tick": "handoff", "outputs": [["data", 0]]}
    ev = Evaluation.from_stim(circuit, logical_intent=settings)
    assert plain.logical_intent is None
    assert ev.logical_intent.delivery_tick == "handoff"
    assert ev.logical_intent.required_paulis() == ("Z",)
    # Intent can move the deadline, but must never change the selected
    # observables, detectors or the results of the diagnostic experiment.
    baseline = plain.verify()
    with pytest.warns(UserWarning, match="D0 uses measurement 0"):
        report = ev.verify()
    assert report.postselect_detectors == baseline.postselect_detectors == (0,)
    assert report.target_observables == baseline.target_observables == (0,)
    assert report.delivery_measurements == 0
    assert report.direct_postselection.status == "violation"
    with pytest.raises(ValueError, match="D0 uses measurement 0"):
        ev.verify(evaluation_mode="live")
    with pytest.warns(UserWarning, match="D0 uses measurement 0"):
        metrics = ev.run(shots=12, decoder=None).metrics
    assert metrics == plain.run(shots=12, decoder=None).metrics
    assert metrics.errors == 12


def test_named_and_numbered_ticks_use_expanded_separators():
    circuit = stim.Circuit("M 0 1 2 3\nREPEAT 2 {\nTICK[cycle]\n}\nTICK[handoff]")
    intent = LogicalIntent(target="T", delivery_tick=2)
    assert Evaluation(circuit, logical_intent=intent).logical_intent == intent
    assert Evaluation(circuit, logical_intent={"target": "T", "delivery_tick": "handoff"}).verify()
    for tick in (3, "cycle", "absent"):
        with pytest.raises(ValueError, match="delivery_tick"):
            Evaluation(circuit, logical_intent=LogicalIntent("T", delivery_tick=tick))


def test_tag_lookup_counts_nested_repeats_without_flattening(monkeypatch):
    circuit = stim.Circuit("""
        REPEAT 2 {
            REPEAT 3 {
                TICK[round]
            }
        }
        REPEAT 1 {
            TICK[handoff]
        }
    """)
    monkeypatch.setattr(stim.Circuit, "flattened", lambda self: pytest.fail("expanded circuit"))
    assert Evaluation(circuit, logical_intent=LogicalIntent("T", delivery_tick="handoff"))
    with pytest.raises(ValueError, match="exactly one"):
        Evaluation(circuit, logical_intent=LogicalIntent("T", delivery_tick="round"))


def test_subset_addresses_and_target_are_snapshots():
    outputs = [["b", 4], ["b", 1], ["other", 4]]
    target = {"product": ["-Y", "T", "+Y"]}
    intent = LogicalIntent(target=target, outputs=outputs)
    outputs[0][0] = "renamed"
    target["product"][0] = "T"
    assert intent.target == {"product": ["-Y", "T", "+Y"]}
    scope = [(0, 2)]
    assert set(intent.required_paulis(scope=scope)) == {"YII", "IIY", "YIY"}
    result, = intent.fidelity({"YII": -1, "IIY": 1, "YIY": -1}, scope=scope)
    assert result == StateFidelity((0, 2), (("b", 4), ("other", 4)), 1, ())


def test_config_round_trip():
    settings = dict(target={"stabilizers": ["+XX", "-ZZ"]},
                    outputs=[["a", 0], ["b", 0]], delivery_tick=0)
    intent = LogicalIntent(**settings)
    assert intent.to_dict() == settings
    assert LogicalIntent(**intent.to_dict()) == intent
    assert LogicalIntent("T").to_dict() == {"target": "T"}


@pytest.mark.parametrize("target, sign", [("T", 1), ("T_DAG", -1)])
def test_single_magic_state_uses_both_axes_without_terminal_observables(target, sign):
    intent = LogicalIntent(target)
    assert intent.required_paulis() == ("X", "Y")
    missing, = intent.fidelity({"X": 0.7})
    assert missing.missing_paulis == ("Y",) and missing.fidelity is None
    complete, = intent.fidelity({"X": 2**-0.5, "Y": sign * 2**-0.5, "Z": 0})
    assert complete.fidelity == pytest.approx(1)
    assert complete.outputs is None


def test_unclipped_estimate_from_separately_sampled_axes():
    result, = LogicalIntent("T").fidelity({"X": 1, "Y": 1})
    assert result.fidelity > 1 and result.infidelity < 0


@pytest.mark.parametrize("size, count", [(1, 6), (2, 19), (3, 31), (4, 35)])
def test_shared_terms_are_deduplicated(size, count):
    intent = LogicalIntent({"product": ["+X", "-Z", "T", "T_DAG"]})
    assert len(intent.required_paulis(scope=size)) == count


@pytest.mark.parametrize("target", [
    "Y", "unknown", {}, {"product": []}, {"product": "T"}, {"stabilizers": []},
    {"product": ["+X"], "stabilizers": ["+X"]}, {"stabilizers": ["XX", "ZZ"]},
    {"stabilizers": ["+XX"]}, {"stabilizers": ["+XI", "+ZI"]},
    {"stabilizers": ["+XX", "-XX"]}, {"stabilizers": ["+XX", "+XX"]},
])
def test_invalid_state_declarations(target):
    with pytest.raises(ValueError):
        LogicalIntent(target)


@pytest.mark.parametrize("outputs", [
    [("b", 0)], [("b", 0), ("b", 0)], [("b", -1), ("b", 1)],
    [("b", True), ("b", 0)], [("", 0), ("b", 0)], ["b0", "b1"],
])
def test_invalid_addresses(outputs):
    with pytest.raises(ValueError):
        LogicalIntent({"product": ["+Z", "+Z"]}, outputs=outputs)


@pytest.mark.parametrize("scope", [
    0, 3, True, "unknown", [], [()], [(0, 0)], [(-1,)], [(2,)], [(True,)],
    [(0, 1), (1, 0)], [0, 1],
])
def test_invalid_scope(scope):
    with pytest.raises(ValueError):
        LogicalIntent({"product": ["+Z", "T"]}).required_paulis(scope=scope)


@pytest.mark.parametrize("means", [
    {"I": 0}, {"+X": 1}, {"XX": 1}, {"X": True}, {"X": float("nan")}, {"X": float("inf")},
    {"X": 10**512}, {"X": -1.1},
])
def test_invalid_logical_expectations(means):
    with pytest.raises(ValueError):
        LogicalIntent("+X").fidelity(means)


def test_partial_stabilizer_targets_are_outside_the_pure_state_contract():
    with pytest.raises(ValueError, match="joint"):
        LogicalIntent({"stabilizers": ["+XX", "+ZZ"]}).required_paulis(scope="individual")


def test_expansion_budget_counts_work_before_deduplication():
    intent = LogicalIntent({"product": ["T"] * 50})
    assert len(intent.required_paulis()) == 100
    for scope in ("joint", 25):
        with pytest.raises(ValueError, match="max_work"):
            intent.required_paulis(scope=scope)
    with pytest.raises(ValueError, match="max_work"):
        intent.fidelity({}, max_work=50 * 3 * 50 - 1)
    with pytest.raises(ValueError, match="max_work"):
        LogicalIntent({"stabilizers": ["+XX", "+ZZ"]}).required_paulis(max_work=7)
