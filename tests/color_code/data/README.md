# Middle-Out Reference Circuits

These Stim circuits are snapshots generated with Chromobius/Clorco's
`midout_color_code_X` construction using uniform circuit noise at `p=0.001`.
The distance and generator-round count are encoded in each filename.

The Color Code tests use them as structural references for qubit coordinates,
CNOT layers, initialization resets, and the first detector layer. They are
kept in the test tree so the suite does not depend on a local Chromobius
checkout or ignored research artifacts.

## 4.8.8 middle-out

`midout_488.sha256` records noiseless CX memory results from the
[Clorco generator](https://github.com/quantumlib/chromobius/blob/30fd419025e7e61aa75a54708ec1dc9d8c3e0863/src/clorco/color_code/_midout_planar_color_code_circuits.py)
in quantumlib/chromobius, copyright 2023 Google LLC, Apache-2.0. See Gidney
and Jones, [Fig. 13](https://arxiv.org/pdf/2312.08813#page=16). The first
three columns are base width, memory basis and Clorco round count.
The remaining columns are SHA-256 digests of the following quantities.

1. Physical coordinates and all timed gates, including control/target order.
2. The multiset of detector parities over measurement records.
3. The logical parity reduced modulo those detector parities.

The comparison expands loops and identifies records by tick and site.
Parallel instruction order, a trailing empty tick, detector ordering and
detector coordinates are outside this comparison. It tests the ideal
schedule and parity relations. Decoder-specific colors, noise probabilities
and logical error rates require separate checks.

To reproduce the fixture, expose the pinned checkout's `src` directory on
`PYTHONPATH` and run this snippet from the repository root with Stim 1.15.0.
The regular test suite requires no Clorco installation.

```python
from itertools import product
from clorco._make_circuit import make_circuit
from tests.color_code.test_midout_488 import _signature

for width, basis, rounds in product((3, 5, 7, 9), "XZ", (2, 3, 10, 11)):
    circuit = make_circuit(
        style=f"midout_color_code_488_{basis}", diameter=width, rounds=rounds,
        convert_to_cz=False, noise_model=None, noise_strength=0, editable_extras={},
    )
    print(width, basis, rounds, *_signature(circuit))
```

The separate noisy test checks the width-five shortest graphlike error
length of two, consistent with the
[authors' test](https://github.com/quantumlib/chromobius/blob/30fd419025e7e61aa75a54708ec1dc9d8c3e0863/src/clorco/color_code/_midout_planar_color_code_circuits_test.py#L44-L85).
A second regression forces X faults after two Z resets in the first layer.
Each fault is detected individually. Together they flip the logical result
with no detection event.
