"""Select a circuit sampler and allocate reproducible worker streams."""

from collections.abc import Callable
from contextlib import AbstractContextManager
from typing import Literal, NamedTuple

import numpy as np
import stim

from .clifft_backend import compile_clifft_sampler
from .stim_backend import compile_stim_sampler


SamplerBackend = Literal["stim", "clifft"]
DEFAULT_SAMPLER: SamplerBackend = "stim"
_Sampler = Callable[[int], tuple[np.ndarray, np.ndarray]]


class _Backend(NamedTuple):
    compile: Callable[[stim.Circuit, int], AbstractContextManager[_Sampler]]
    seed_per_batch: bool = False


_BACKENDS: dict[SamplerBackend, _Backend] = {
    "stim": _Backend(compile_stim_sampler),
    "clifft": _Backend(compile_clifft_sampler, seed_per_batch=True),
}
SAMPLER_BACKENDS = tuple(_BACKENDS)


def _run_seed(seed: int, *, mix: bool) -> int:
    """Validate a run seed and optionally spread adjacent seeds before batch offsets."""
    if type(seed) is not int or not 0 <= seed < 2**64:
        raise ValueError("seed must be an unsigned 64-bit integer")
    if not mix:
        return seed
    return int(np.random.SeedSequence(seed).generate_state(1, dtype=np.uint64)[0])


def compile_sampler(
    circuit: stim.Circuit,
    *,
    backend: SamplerBackend = DEFAULT_SAMPLER,
    seed: int = 0,
    worker_id: int | None = None,
    max_batches: int | None = None,
) -> AbstractContextManager[_Sampler]:
    """Open a sampler returning unpacked detector and observable flips.

    Call the returned context's sampler with a shot count. Both boolean
    arrays have one row per shot and use the circuit's noiseless reference.
    For raw Clifford+T text and EXP_VAL results use ClifftSampler directly.

    Parallel callers must supply a zero-based worker ID and the same upper
    bound on batches per worker so consecutive seeds stay disjoint.
    """
    if backend not in SAMPLER_BACKENDS:
        raise ValueError(f"Unknown sampler backend {backend!r}")
    adapter = _BACKENDS[backend]
    # Single-process Stim receives the original seed unchanged.
    seed = _run_seed(seed, mix=worker_id is not None or adapter.seed_per_batch)
    if worker_id is not None or max_batches is not None:
        if type(worker_id) is not int or worker_id < 0 or type(max_batches) is not int or max_batches < 1:
            raise ValueError("Parallel sampling requires a nonnegative worker_id and positive max_batches")
        stride = max_batches if adapter.seed_per_batch else 1
        offset = worker_id * stride
        if offset + stride > 2**64:
            raise ValueError("Worker streams exceed the 64-bit seed space")
        seed = (seed + offset) % 2**64
    return adapter.compile(circuit, seed)
