"""Wall-clock solver deadlines cannot certify a deterministic fault order."""

import pytest

from lightstim import Evaluation
from lightstim.analysis.faults import FaultEnumerator
from lightstim.evaluation import verify_fault_tolerance
from lightstim.noise import NoiseConfig
from lightstim.simulation.decoder_backend import DecoderConfig

from .test_evaluation_pipeline import _rotated_memory


pytestmark = pytest.mark.smoke


@pytest.fixture(scope="module")
def memory():
    return _rotated_memory(
        live_boundary=True, noise_model="circuit_level", noise_params=NoiseConfig(p_meas=.01),
    )


@pytest.mark.parametrize("decoder", [
    DecoderConfig("mle-ilp", params={"time_limit": .003}),
    DecoderConfig.chain([{"name": "mle", "params": {"time_limit": 1}}, "pymatching"]),
    DecoderConfig.chain(["ilp", DecoderConfig("ilp", params={"time_limit": .1})]),
])
def test_mle_deadline_cannot_establish_failure_order(memory, decoder):
    task = Evaluation(memory, evaluation_mode="live", decoder=decoder)
    experiment = FaultEnumerator(memory, decoder_config=decoder)
    for report in (task.verify_fault_tolerance(max_order=1),
                   verify_fault_tolerance(experiment, max_order=1)):
        assert report.status == "inconclusive" and "time_limit=0" in report.detail
        assert report.minimum_order is report.lower_bound is report.enumeration is None
        assert report.decoder == decoder
    assert task.fault_distance(max_order=1).lower_bound == 2
    # Timed execution and lower-level enumeration remain available.
    assert task.run(shots=4).metrics.scored == 4
    assert experiment.enumerate(max_order=0).per_order[0].configurations == 1


def test_explicit_unlimited_mle_and_invalid_deadlines(memory):
    task = Evaluation(memory, decoder=DecoderConfig("mle", params={"time_limit": 0}))
    assert task.verify_fault_tolerance(max_order=1).status == "passed_through_order"
    for invalid in (-1, float("inf")):
        with pytest.raises(ValueError, match="time_limit"):
            task.verify_fault_tolerance(
                max_order=1, decoder=DecoderConfig("mle", params={"time_limit": invalid}),
            )
