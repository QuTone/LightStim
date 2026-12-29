"""Stim sampling of detector and observable flips."""

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from functools import partial

import numpy as np
import stim

from lightstim.ir._physical_unitary import T_PROXY_ERROR, has_t_proxy


@contextmanager
def compile_stim_sampler(
    circuit: stim.Circuit, seed: int,
) -> Iterator[Callable[[int], tuple[np.ndarray, np.ndarray]]]:
    """Reuse one detector sampler across batches."""
    if has_t_proxy(circuit):
        raise ValueError(T_PROXY_ERROR)
    sampler = circuit.compile_detector_sampler(seed=seed)
    yield partial(sampler.sample, bit_packed=False, separate_observables=True)
