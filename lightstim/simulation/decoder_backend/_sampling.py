"""Compile shot samplers that return Stim-relative detector and observable flips."""

from collections.abc import Iterator
from contextlib import contextmanager
from functools import partial

import numpy as np
import stim

from ..clifft_backend import ClifftSampler


def _clifft_lines(circuit: stim.Circuit) -> Iterator[str]:
    """Keep full probability precision when passing a Stim circuit as text."""
    for op in circuit:
        if isinstance(op, stim.CircuitRepeatBlock):
            # Clifft consumes untagged instructions. Keep repetitions compact.
            yield f"REPEAT {op.repeat_count} {{"
            yield from _clifft_lines(op.body_copy())
            yield "}"
            continue
        text = str(op)
        args = op.gate_args_copy()
        if args and stim.gate_data(op.name).is_noisy_gate:
            # Stim display text rounds to six significant digits. The last
            # opening parenthesis follows any parentheses in an instruction tag.
            prefix, _, rest = text.rpartition("(")
            text = prefix + "(" + ",".join(map(repr, args)) + ")" + rest.partition(")")[2]
        yield text


def _validate_record_observables(circuit: stim.Circuit) -> None:
    for instruction in circuit:
        if isinstance(instruction, stim.CircuitRepeatBlock):
            _validate_record_observables(instruction.body_copy())
        elif instruction.name == "OBSERVABLE_INCLUDE" and any(
            not target.is_measurement_record_target for target in instruction.targets_copy()
        ):
            raise ValueError("Clifft pipeline sampling does not support Pauli targets in OBSERVABLE_INCLUDE")


@contextmanager
def _compile_sampler(
    circuit: stim.Circuit,
    *,
    backend: str,
    seed: int,
    stream_offset: int | None = None,
):
    if stream_offset is not None or backend == "clifft":
        # Workers and Clifft batches consume adjacent seeds. Mix the run seed
        # before reserving those ranges so adjacent runs do not reuse samples.
        start = int(np.random.SeedSequence(seed).generate_state(1, dtype=np.uint64)[0])
        seed = (start + (stream_offset or 0)) % 2**64
    if backend == "stim":
        sampler = circuit.compile_detector_sampler(seed=seed)
        yield partial(sampler.sample, bit_packed=False, separate_observables=True)
        return

    if backend != "clifft":
        raise ValueError(f"Unknown sampler backend {backend!r}")

    # Hidden Pauli-frame contributions cannot be reconstructed from records.
    _validate_record_observables(circuit)
    converter = circuit.compile_m2d_converter()
    with ClifftSampler("\n".join(_clifft_lines(circuit)), seed=seed) as sampler:
        def sample(shots: int) -> tuple[np.ndarray, np.ndarray]:
            batch = sampler.sample_batch(shots)
            # Clifft returns unpacked uint8 records. Stim interprets uint8 as bit packed.
            return converter.convert(
                measurements=batch.measurements.astype(np.bool_, copy=False),
                separate_observables=True,
            )

        yield sample
