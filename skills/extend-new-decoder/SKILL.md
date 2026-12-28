---
name: extend-new-decoder
description: >
  Integrate a new decoder into LightStim's decoder backend so it works
  with `SimulationPipeline` and `DecoderConfig`. Use this skill whenever
  the user asks to add a custom decoder, wrap a third-party decoder
  library (e.g. a neural decoder, a research-paper decoder), register a
  CPU or GPU decoder backend, build a decoder from scratch using a DEM,
  or extend the existing BPOSD/PyMatching/MWPF stack with a new variant.
user-invocable: true
---

# Add a New Decoder

Register a factory under a name and backend (`cpu`, `gpu` or `fpga`).
A notebook can call `register_decoder` at runtime and resolve that name
immediately. For a new built-in decoder, include the following changes.

1. **One new file** in `lightstim/simulation/decoder_backend/decoders/`.
2. **One soft-import line** in `decoders/__init__.py`.
3. **One smoke test** in `tests/test_simulation_backend_quality.py`.

See [Add a decoder](../../tutorials/how-to-add-new-decoders.ipynb) for
runnable plugin examples and [Combine decoders](../../tutorials/how-to-combine-decoders.ipynb)
for live selection, recovery and retries.

## Which pattern?

| Situation | Pattern |
|---|---|
| Upstream library ships a `sinter.Decoder` | **A** — register the class directly |
| The solver uses a circuit or returns batch diagnostics | Implement `compile(context)` and return `DecodeResult` |
| The solver consumes a check matrix | **C** — subclass `ExternalDecoder` |
| Your solver needs a custom model or memory lifecycle | **B** — compile once from a shared context |

---

## Native contract and Sinter compatibility

Use `compile_decoder(decoder, DecoderContext(circuit))` for a registered decoder.
Native plugins implement `compile(context)`. A compiled solver takes unpacked
binary rows through `decode_batch(syndromes)` and returns `DecodeResult` with
predictions of shape `(shots, num_observables)`. Return one boolean per row in
`converged` for a decoder that can escalate. An unreported mask is valid only
at the end of a chain. Use `context.matrices` to share sparse matrices across
stages. `context.graphlike.dem` requests a decomposed model.

The Sinter adapter also accepts `compile_decoder_for_dem(*, dem)` and
`decode_shots_bit_packed(*, bit_packed_detection_event_data)`. Packed input
and output use little-endian bytes. Use `as_sinter_decoder(plugin)` to export
a native plugin. `ExternalDecoder` supports both APIs.

### Optional sector solver

Register `sector_solver=YourFactory` alongside recovery to support
`ComplementaryGap`. The factory receives a projected DEM context and its
`DecoderConfig`. It returns a solver implementing `solve_sectors(rows)`.
Return a `SectorResult` with one cost interval per shot and logical
hypothesis. Test both columns and the projection against an independent
example. See [the contract](../../docs/api/simulation.md#registering-a-sector-solver).

## Pattern A — register a Sinter implementation

```python
# decoders/my_decoder.py
from ..registry import register_decoder

try:
    from mwpf import SinterMWPFDecoder
    register_decoder("mwpf-demo", SinterMWPFDecoder)
except ImportError:
    pass
```

Use a new demo name to preserve the built-in MWPF sector solver.
See `mwpf.py` for direct registration. Use the native contract for solvers
that can report convergence or need the original circuit. LDPC 3 and
Relay-BP are examples.

**Lazy variant** (`tesseract.py`): when the upstream package is a native
extension whose import can fail on a given host, don't import it at module
load. Register a thin `sinter.Decoder` subclass that imports inside
`__init__` and delegates `compile_decoder_for_dem` to the upstream object,
guarded by `importlib.util.find_spec` so a broken wheel breaks only
`DecoderConfig("tesseract")` and not the whole registry. This also covers the
case — as with Tesseract — where the upstream class merely duck-types the
sinter interface instead of subclassing it.

Keep parameter translation in the backend. The CPU adapter in `ldpc.py`
supports existing BP+OSD names alongside the LDPC 3 keyword vocabulary.
GPU settings stay in `cudaqx.py`.

---

## Pattern C — `ExternalDecoder` facade (recommended for non-sinter)

Subclass, declare `output_type`, build in `setup`, implement **one** of
`decode_single` / `decode_batch`. The facade converts corrections into observable
predictions and normalizes failure flags. The Sinter adapter handles packed
input and output.

```python
import numpy as np
from ..external import ExternalDecoder
from ..registry import register_decoder

class MyDecoder(ExternalDecoder):
    output_type = "correction"   # REQUIRED, no default — see below

    def setup(self, *, H, obs_matrix, priors, num_detectors,
              num_observables, dem):
        # Called once per DEM. self.params holds DecoderConfig(params=...).
        # H / obs_matrix are scipy CSR; .toarray() only for small DEMs.
        self._inner = my_lib.Decoder(H, priors, **self.params)

    def decode_single(self, syndrome):        # (n_dets,) uint8, unpacked
        correction, converged = self._inner.run(syndrome)
        return correction, converged          # flag: True/None ok, False failed

register_decoder("my-decoder", MyDecoder, backend="cpu")
```

Three knobs:

- **`output_type`** — `"correction"`: you return a correction over error
  mechanisms, length `H.shape[1]`, and LightStim computes the observable
  flips. `"observables"`: you return the logical flips directly, length
  `n_obs`. Forgetting it raises at compile time.
- **single vs batch** — implement whichever is natural
  (`decode_batch(syndromes) -> (preds, flags)`); LightStim bridges the other.
- **failure flags** — return `False` for shots the decoder failed on (e.g. BP
  non-convergence), `True`/`None` otherwise.
  `DecoderConfig(on_decode_failure=...)` decides what a `False` means:
  `"error"` (default, count as logical error), `"discard"` (herald it out of
  the denominator), `"ignore"` (trust the prediction).

What `setup` receives: the facade calls
`dem_to_matrices(dem, sparse=True, merge_duplicates=True)`, so `H` and
`obs_matrix` are CSR and duplicate-footprint mechanisms are already merged —
**`H.shape[1]` can be smaller than `dem.num_errors`** (gotcha 2).

See `tests/test_simulation_backend_quality.py` for examples and the LDPC 3
`bp-demo` in `tutorials/how-to-add-new-decoders.ipynb` for batch corrections.

---

## Pattern B — custom decoder from the DEM (full control)

Use the native contract for custom model construction or GPU memory
management. See `decoders/cudaqx.py` for an example. Use `context.matrices`
for the shared sparse representation, or `context.correlated.matrices` to
keep joint faults together.

Get matrices from the shared helper — never re-derive the conversion:

```python
from ..dem_matrices import dem_to_matrices

H, obs_matrix, priors = dem_to_matrices(dem)              # dense uint8, C-order
H, obs_matrix, priors = dem_to_matrices(dem, sparse=True) # scipy CSR
```

Two behaviours it encodes that hand-rolled versions get wrong:

- **Parity, not assignment.** stim cancels a target listed an even number of
  times (`error(0.1) D0 D0 D1` flips only `D1`); the helper XORs. Writing
  `H[d, e] = 1` yourself silently builds a wrong matrix.
- **`merge_duplicates=True` (default) changes the column count.** Mechanisms
  with identical (detector, observable) footprints fuse into one column,
  priors combined with the XOR rule `p1(1-p2) + p2(1-p1)` — stim leaves such
  duplicates in z_only-style circuits and they measurably degrade BP. Pass
  `merge_duplicates=False` if you need DEM-column alignment.

Return a solver whose `decode_batch` accepts unpacked rows. If your solver
produces corrections, project them onto the observable matrix and return
`DecodeResult`. The Sinter adapter handles packing at the boundary.

---

## Ship it

**Soft-import** in `decoders/__init__.py` so missing libraries never break the
registry:

```python
if importlib.util.find_spec("my_lib") is not None:
    try:
        from . import my_decoder  # noqa: F401 — registers my-decoder/cpu
    except ImportError as exc:
        _log.debug("my_decoder import failed: %s", exc)
```

**Smoke test** in `tests/test_simulation_backend_quality.py`:

```python
def test_my_decoder_registered_and_runs():
    importorskip_safe("my_lib")   # or pytest.importorskip
    assert "my-decoder" in list_decoders()
    stats = SimulationPipeline(
        decoder_config=DecoderConfig("my-decoder"),
        max_shots=200, max_errors=10_000, batch_size=100,
        num_workers=1, print_progress=False,
    ).run(_simple_observable_circuit(error_probability=0.1))
    assert stats.shots > 0
```

Run `python -m pytest tests/ -m "not slow" -q` before opening a PR,
and document any new `params` in `lightstim/simulation/README.md`.

---

## Gotchas

1. **Bit order is little-endian** (LSB-first) for syndromes in and predictions
   out. Big-endian gives the right shapes and wrong answers. (Pattern C
   handles this for you.)
2. **`H.shape[1]` is the mechanism count, not `dem.num_errors`** — duplicate
   merging can shrink it (a chen_p96 z_only DEM had ~36k duplicate columns).
   Sizing a `"correction"` output from the DEM gives wrong-length predictions.
3. **C-contiguous matrices for GPU/C extensions** — `dem_to_matrices` dense
   output is `order="C"`; keep it that way or the decode silently transposes.
4. **GPU decoders need `num_workers=1`** — `cudaq_qec` pre-allocates GPU
   memory per compile; more workers OOM or corrupt results.
5. **Failure flags need `SimulationPipeline`** — the native result carries them.
   Sinter exports preserve `last_flags` for direct calls but raw
   `sinter.collect` scores the packed predictions alone.

---

## Where things live

| File | What it is |
|---|---|
| `decoder_backend/registry.py` | `register_decoder()`, `get_decoder()`, `list_decoders()` |
| `decoder_backend/decoders/__init__.py` | soft-import dispatcher — add your import here |
| `decoder_backend/decoders/mwpf.py` | Pattern A direct registration |
| `decoder_backend/decoders/tesseract.py` | Pattern A lazy variant — deferred native import |
| `decoder_backend/decoders/ldpc.py` | LDPC 3 batch solvers and parameter translation |
| `decoder_backend/decoders/cudaqx.py` | Pattern B reference (DEM matrices + GPU) |
| `decoder_backend/external.py` | Pattern C — the `ExternalDecoder` facade |
| `decoder_backend/decoders/relay_bp.py` | Native sparse matrix solver with batch diagnostics |
| `decoder_backend/decoders/chain.py` | multi-level chain over registered decoders |
| `decoder_backend/dem_matrices.py` | `dem_to_matrices(dem, *, sparse, merge_duplicates)` |
| `decoder_backend/pcm.py` | older `dem_to_check_matrices` — merges priors by **summing**; prefer `dem_to_matrices` |
| `decoder_backend/config.py` | `DecoderConfig` (incl. `on_decode_failure`) |
| `tutorials/how-to-add-new-decoders.ipynb` | Runnable native, sector, matrix and Sinter examples |
