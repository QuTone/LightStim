"""Compile a small decoder's prediction rule for in-circuit feedback."""

from collections.abc import Sequence
from dataclasses import dataclass
import re

import numpy as np
import stim

from ._accounting import validate_targets
from .core import DecoderContext, compile_decoder


def _dem_observable_ids(dem):
    # Shift instructions affect detectors only. Visit each repeat body once.
    for op in dem:
        if isinstance(op, stim.DemRepeatBlock):
            yield from _dem_observable_ids(op.body_copy())
        elif op.type in ("error", "logical_observable"):
            for target in op.targets_copy():
                if target.is_logical_observable_id():
                    yield target.val


def _check_dimensions(num_detectors, targets):
    if type(num_detectors) is not int or not 1 <= num_detectors <= 16:
        raise ValueError("One Clifft table requires 1 to 16 syndrome inputs")
    if (not 1 <= len(targets) <= 32 or any(type(i) is not int or i < 0 for i in targets)
            or len(set(targets)) != len(targets)):
        raise ValueError("Expected 1 to 32 distinct nonnegative target observable IDs")


@dataclass(frozen=True)
class FeedbackTable:
    """Logical flip predictions indexed by reference-adjusted syndrome bits.

    Detector 0 is the most significant bit of the index. The first requested
    observable is the most significant bit of each packed integer prediction.
    """

    num_detectors: int
    target_observables: tuple[int, ...]
    entries: tuple[int, ...]

    def __post_init__(self):
        targets = tuple(self.target_observables)
        _check_dimensions(self.num_detectors, targets)
        entries = tuple(self.entries)
        if len(entries) != 1 << self.num_detectors or any(
            type(value) is not int or not 0 <= value < 1 << len(targets) for value in entries
        ):
            raise ValueError("Expected one packed prediction per syndrome, fitting the target width")
        object.__setattr__(self, "target_observables", targets)
        object.__setattr__(self, "entries", entries)

    def to_clifft(self, name: str, *, rec_offsets: Sequence[int]) -> str:
        """Emit a named CONTROL_TABLE and one MCONTROL call as Clifft text.

        Supply negative record offsets at the decision point in detector order.
        The caller must already have written each parity XOR its reference bit
        to the measurement record. MCONTROL appends one predicted flip per
        target in the requested order. XOR each prediction with its raw logical
        measurement exactly once to obtain the corrected control bit.
        """
        if not re.fullmatch(r"[a-zA-Z_][a-zA-Z0-9_]*", name):
            raise ValueError("Expected a simple control table name")
        if len(rec_offsets) != self.num_detectors or any(
            type(i) is not int or i >= 0 for i in rec_offsets
        ):
            raise ValueError("Expected one negative rec offset per detector")
        data = ",".join(map(str, self.entries))
        records = " ".join(f"rec[{i}]" for i in rec_offsets)
        return (f"CONTROL_TABLE[{name}]({data})\n"
                f"MCONTROL[{name}]({len(self.target_observables)}) {records}\n")


def compile_feedback_table(
    decoder, context: DecoderContext, *, target_observables: Sequence[int],
) -> FeedbackTable:
    """Tabulate a deterministic, stateless decoder for one decision point.

    Supply a model using only the syndrome bits available at this point and
    labeling flips of the logical measurements being corrected. Each supplied
    circuit or DEM must declare the requested targets. A DEM can declare an
    unaffected target with logical_observable. The caller is responsible for
    the reference bits, record order and timing.

    Compilation decodes all 2**n input patterns for 1 to 16 detectors and
    packs up to 32 targets. A reported failure to converge aborts compilation.
    A solver without convergence flags must supply a prediction for every
    pattern. The resulting table runs without calling the decoder mid-shot.
    Clifft is only needed to execute the emitted text.
    """
    n = context.num_detectors
    targets = tuple(target_observables)
    _check_dimensions(n, targets)
    if context.circuit is not None:
        validate_targets(context.circuit, targets)
    # Check an explicit DEM independently, without forcing DEM extraction
    # for decoders that operate directly on a circuit.
    if context._provided_dem is not None:
        declared = set(_dem_observable_ids(context.dem))
        for i in targets:
            if i not in declared:
                raise ValueError(f"Decoder model has no declared target observable L{i}")

    solver = compile_decoder(decoder, context)
    entries = []
    shifts = np.arange(n - 1, -1, -1, dtype=np.int64)
    for start in range(0, 1 << n, 256):
        ids = np.arange(start, min(start + 256, 1 << n), dtype=np.int64)
        rows = ((ids[:, None] >> shifts) & 1).astype(np.uint8)
        result = solver.decode_batch(rows)
        if result.converged is not None and not np.all(result.converged):
            failed = int(ids[np.flatnonzero(~np.asarray(result.converged))[0]])
            raise ValueError(f"No converged prediction for syndrome {failed:0{n}b}")
        for row in result.predictions[:, targets]:
            value = 0
            for bit in row:
                value = (value << 1) | int(bit)
            entries.append(value)
    return FeedbackTable(n, targets, tuple(entries))
