# LightStim

LightStim builds and evaluates quantum error correction protocols with
[Stim](https://github.com/quantumlib/Stim). Describe a code patch and its
operations to generate detectors and logical observables, or start from an
annotated Stim circuit. Inspect the records used for postselection, decode
with PyMatching and report the acceptance rate alongside the conditional
logical error rate.

If you have an annotated circuit with a measured logical observable,
import `Evaluation` from `lightstim` and use
`result = Evaluation("memory.stim").run(shots=256)`. A `stim.Circuit`
works in place of the path. Read `result.verification` for the checks
and `result.metrics` for counts and rates.

## Try a surface code memory

Use Python 3.11 or newer in a fresh virtual environment.

```bash
python -m pip install "lightstim==1.0.0"
```

```python
from lightstim import Evaluation
from lightstim.protocols import MemoryExperiment
from lightstim.qec_code.surface_code.rotated import (
    RotatedSurfaceCode, RotatedSurfaceCodeExtractionBlock,
)

experiment = MemoryExperiment(
    qec_patch=RotatedSurfaceCode(distance=3),
    extraction_block_class=RotatedSurfaceCodeExtractionBlock,
    rounds=3, basis="Z", live_boundary=True,
)
circuit = experiment.build()
task = Evaluation(circuit, evaluation_mode="live", postselect_detectors=[19])
result = task.run(shots=256)
print(result.metrics)
```

In this noiseless check all 256 attempts should be accepted and scored,
with zero errors. The decision can use detector 19 before final readout.
Selecting detector 20 instead requires later measurements, so live mode
rejects that setting.

Follow the [evaluation tutorial](https://github.com/QuTone/LightStim/blob/v1.0.0/docs/api/evaluation.md)
to add noise and compare acceptance, conditional error rate and resource
cost. The second example uses `lightstim[clifft]==1.0.0` on Python 3.12 to
check an encoded T state against an independent target.

See the [installation guide](https://github.com/QuTone/LightStim/blob/v1.0.0/docs/getting_started.md)
for native acceleration and optional dependencies, the
[release notes](https://github.com/QuTone/LightStim/blob/v1.0.0/CHANGELOG.md)
for API changes, and the [LightStim paper](https://arxiv.org/abs/2604.21472)
for the method.
