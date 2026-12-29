# Find a protocol

Import experiment classes from `lightstim.protocols`. Existing module imports
such as `from lightstim.protocols.memory import MemoryExperiment` resolve to
the same classes. The links below open the implementations.

## Build a measured circuit

For a memory experiment, start with the stable `build()` and `Evaluation`
interfaces. This example prepares a logical Z eigenstate and checks three
noiseless rounds of a distance-three rotated surface code.

```python
from lightstim import Evaluation
from lightstim.protocols import MemoryExperiment
from lightstim.qec_code.surface_code.rotated import (
    RotatedSurfaceCode, RotatedSurfaceCodeExtractionBlock,
)

experiment = MemoryExperiment(
    qec_patch=RotatedSurfaceCode(distance=3),
    extraction_block_class=RotatedSurfaceCodeExtractionBlock,
    rounds=3, basis="Z",
)
result = Evaluation(experiment.build()).run(shots=256)
assert result.metrics.accepted == 256 and result.metrics.errors == 0
```

See [Getting Started](../../docs/getting_started.md) for noise, decoding
and postselection. Code geometry and logical representatives live in
[`qec_code`](../qec_code/).

| Task | Experiment classes |
| --- | --- |
| Store a logical state | [`MemoryExperiment`](memory.py), [`PQRMMemoryExperiment`](pqrm_memory.py), [`RotatedSurfaceDefectMemoryExperiment`](rotated_surface_defect.py) |
| Change a patch's size | [`RotatedSurfaceEnlargeExperiment`](rotated_surface_enlarge.py), [`RotatedSurfaceShrinkExperiment`](rotated_surface_shrink.py), [`UnrotatedSurfaceEnlargeExperiment`](unrotated_surface_enlarge.py), [`UnrotatedSurfaceShrinkExperiment`](unrotated_surface_shrink.py) |
| Measure joint parities | [`TwoPatchLSExperiment`](two_patch_ls.py), [`RotatedSurfacePPMExperiment`](rotated_surface_ppm.py), [`CrossLSExperiment`](cross_ls/cross_ls_experiment.py) for surface and PQRM codes |
| Compare CNOT implementations | [`CNOTLSExperiment`](cnot_ls.py) for lattice surgery, [`CNOTTransExperiment`](cnot_trans.py) for transversal gates |
| Test logical gates and syndrome extraction | [`ColorCodeCliffordExperiment` and `ColorCodeSteaneExperiment`](color_clifford.py), [`ToricInBlockCZExperiment`](toric_in_block_cz.py) |
| Prepare entanglement or teleport a state | [`GHZExperiment`](ghz.py), [`ThreePatchExperiment`](three_patch.py), [`BellTeleportTG`, `BellTeleportXXLS` and `BellTeleportZZLS`](bell_teleportation.py) |
| Inject a state | [`StateInjectionExperiment`](state_injection.py), [`ColorRZZInjectionExperiment`](color_rzz_injection.py) |
| Teleport a logical S gate | [`SGateTeleportExperiment`](gate_teleport.py), [`ColorMagicTeleportationExperiment`](color_magic_teleportation.py) |

## Deliver a physical T or T† state (experimental)

| Protocol | Default target on the prepared input |
| --- | --- |
| [`SteaneTTeleportationExperiment`](steane_t_teleportation/experiment.py) | T with measurement-controlled feedback |
| [`PQRMTransversalTExperiment`](pqrm_transversal_t/experiment.py) | T on the 15-qubit code |
| [`ColorCodeCultivationExperiment`](color_code_cultivation/experiment.py) | T† before escape. Select `gate="T"` for the conjugate schedule. |

Import these classes from the same package. Use `build_delivery()` for the
physical program and `build_proxy()` for tracking and visualization. The
proxy replaces physical phases with tagged Clifford gates.

For a [noiseless target check](../../docs/api/evaluation.md#verify-a-physical-t-delivery),
pass the delivery to `verify_logical_intent`. To estimate logical state
infidelity on a fixed input with Clifft, import `evaluate_magic_state`
from `lightstim.evaluation`. The
[noisy example](../../docs/api/evaluation.md#measure-logical-target-errors-in-the-three-t-examples)
uses `result.metrics.logical_infidelity` for ideal recovery on live acceptances
and `result.metrics.in_code_infidelity` for the subset with silent terminal checks.

## Function-based builders

The package also exports [`build_ls_distillation_circuit`](ls_distillation.py)
and [`build_tg_distillation_circuit`](tg_distillation.py) for 7-to-1 Y-state
distillation. For specialized gate checks, import builders directly from
[`fold_transversal`](fold_transversal.py),
[`rotated_logical_s`](rotated_logical_s.py) or
[`hgp_logical_gates`](hgp_logical_gates.py).
