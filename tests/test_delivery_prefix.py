"""Delivery cuts retain all physical operations preceding the selected TICK."""

import pytest
import stim

from lightstim.evaluation._delivery_prefix import delivery_prefix, resolve_delivery_tick


pytestmark = pytest.mark.smoke


def test_named_cut_inside_a_single_iteration_preserves_noise_and_tags():
    circuit = stim.Circuit("""
        TICK[start]
        REPEAT 3 {
            M[read](0.123456789) 0
        }
        REPEAT[stage] 1 {
            X_ERROR[gate](0.0123456789) 1
            TICK[handoff]
            M 1
        }
    """)
    original = circuit.copy()
    expected = circuit[:2]
    expected.append(stim.CircuitRepeatBlock(1, circuit[2].body_copy()[:1], tag="stage"))
    assert delivery_prefix(circuit, 0) == (stim.Circuit(), "start")
    assert delivery_prefix(circuit, "handoff") == delivery_prefix(circuit, 1) == (expected, "handoff")
    assert circuit == original


def test_numeric_cut_splits_only_the_final_nested_iteration(monkeypatch):
    circuit = stim.Circuit("""
        REPEAT[round] 1000000000 {
            REPEAT 3 {
                TICK[cycle]
                M 0
                TICK
                R 0
            }
        }
        TICK[end]
    """)
    monkeypatch.setattr(stim.Circuit, "flattened", lambda self: pytest.fail("expanded circuit"))
    assert resolve_delivery_tick(circuit, "end") == 6_000_000_000
    assert delivery_prefix(circuit, "end") == (circuit[:1], "end")
    prefix, tag = delivery_prefix(circuit, 5_999_999_999)
    assert tag == ""
    assert prefix.num_ticks == 5_999_999_999
    assert len(prefix) == 2 and prefix[0].repeat_count == 999_999_999
    assert prefix[0].tag == prefix[1].tag == "round"
    last = prefix[1].body_copy()
    assert last[0].repeat_count == 2
    assert last[1:] == stim.Circuit("TICK[cycle]\nM 0")


@pytest.mark.parametrize("tick", [-1, 4, False, 0.5, "", " ", "absent", "a", "b"])
def test_invalid_or_ambiguous_cut(tick):
    circuit = stim.Circuit("TICK[a]\nREPEAT 2 {\nTICK[b]\n}\nTICK[a]")
    with pytest.raises(ValueError, match="delivery_tick"):
        delivery_prefix(circuit, tick)
