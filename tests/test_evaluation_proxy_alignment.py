"""Only compare Stim annotations on schedules with matching physical proxies."""

import pytest
import stim

from lightstim import Evaluation
from lightstim.protocols.color_rzz_injection import ColorRZZInjectionExperiment
from lightstim.protocols.pqrm_transversal_t import PQRMTransversalTExperiment


pytestmark = pytest.mark.smoke


def test_transversal_t_proxy_does_not_align_with_literal_cliffords():
    proxy = PQRMTransversalTExperiment().build_proxy()
    task = Evaluation(proxy)
    assert task.compare_spaces(proxy).equivalent
    literal = stim.Circuit(str(proxy).replace("[true-T]", ""))
    for a, b in ((proxy, literal), (literal, proxy)):
        report = Evaluation(a).compare_spaces(b)
        assert report.equivalent is None and "mismatch" in report.detail


@pytest.mark.parametrize("injection, tag", [("rzz", "RZZ_STANDIN"), ("unitary", "RZ_STANDIN")])
def test_classification_requires_consistent_physical_tags(injection, tag):
    protocol = ColorRZZInjectionExperiment(injection=injection, readout="none")
    proxy = protocol.build()
    # A change to a syndrome extraction label leaves the operation unchanged.
    relabelled = stim.Circuit(str(proxy).replace("[SE_start]", "[round]"))
    assert Evaluation(relabelled).verify_classification(protocol).complete
    literal = stim.Circuit(str(proxy).replace(f"[{tag}]", ""))
    report = Evaluation(literal).verify_classification(protocol)
    assert report.status == "incomparable" and report.complete is None
    assert "mismatch" in report.detail
