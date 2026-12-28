"""Friendly base class for integrating an external decoder.

Most third-party / research decoders are *not* ``sinter``-compatible: they want
a parity-check matrix and priors, they operate on plain (unpacked) syndrome
arrays, and some of them can *fail to converge* (BP) — a fact the standard
``sinter`` bit-packed contract has no way to express.

This facade projects corrections onto logical observables. A subclass only
has to:

1. declare ``output_type`` (``"correction"`` or ``"observables"``),
2. build its decoder in :meth:`setup` (called once per DEM), and
3. implement :meth:`decode_batch` *or* :meth:`decode_single` (whichever is
   natural — lightstim bridges the other).

Everything else — bit-packing, the observable-matrix multiply, and routing
per-shot convergence flags to the pipeline — is handled here.

Example::

    from lightstim.simulation.decoder_backend.external import ExternalDecoder
    from lightstim.simulation.decoder_backend.registry import register_decoder

    class MyDecoder(ExternalDecoder):
        output_type = "correction"

        def setup(self, *, H, priors, **_):
            self._inner = my_lib.Decoder(H, priors, **self.params)

        def decode_single(self, syndrome):
            correction, converged = self._inner.decode(syndrome)
            return correction, converged   # flag=None means "always converged"

    register_decoder("my-decoder", MyDecoder, backend="cpu")
"""

from __future__ import annotations

from copy import copy, deepcopy
from typing import Any

import numpy as np
import stim

from .core import CompiledDecoder, DecoderContext, DecodeResult, _bits
from .sinter_adapter import SinterCompatibleDecoder

# Permitted values for ``ExternalDecoder.output_type``.
_OUTPUT_CORRECTION = "correction"
_OUTPUT_OBSERVABLES = "observables"
_OUTPUT_TYPES = (_OUTPUT_CORRECTION, _OUTPUT_OBSERVABLES)


class ExternalDecoder(SinterCompatibleDecoder):
    """Base class for user-supplied decoders. Subclass and override.

    Class attribute:
        output_type: **Required.** ``"correction"`` if :meth:`decode_batch` /
            :meth:`decode_single` return a correction over error mechanisms
            (length ``n_error_mechanisms``) — lightstim then computes the
            observable flips for you. ``"observables"`` if they already return
            logical-observable flips (length ``n_observables``).
    """

    # Subclasses MUST set this; left None so a forgotten declaration fails loudly
    # rather than silently decoding on the wrong axis.
    output_type: str | None = None

    def __init__(self, **params: Any) -> None:
        # Stored as primitives so the instance is picklable across workers.
        self.params = dict(params)

    # ------------------------------------------------------------------ #
    # Override hooks
    # ------------------------------------------------------------------ #

    def setup(
        self,
        *,
        dem: stim.DetectorErrorModel,
        H: np.ndarray,
        obs_matrix: np.ndarray,
        priors: np.ndarray,
        num_detectors: int,
        num_observables: int,
    ) -> None:
        """Build the underlying decoder. Called once per DEM, before any decode.

        Override and keep whatever you need on ``self``. Accept ``**_`` to
        ignore the arguments you don't use.
        """

    def decode_batch(
        self, syndromes: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray | None]:
        """Decode a batch of syndromes.

        Args:
            syndromes: uint8 array, shape ``(n_shots, n_detectors)``, unpacked.

        Returns:
            ``(predictions, flags)`` where ``predictions`` is a uint8 array of
            shape ``(n_shots, k)`` — ``k = n_error_mechanisms`` if
            ``output_type == "correction"`` else ``n_observables`` — and
            ``flags`` is either ``None`` (every shot converged) or a boolean
            array of shape ``(n_shots,)`` that is ``False`` for shots the
            decoder failed on.
        """
        raise NotImplementedError

    def decode_single(
        self, syndrome: np.ndarray
    ) -> tuple[np.ndarray, bool | None]:
        """Decode one syndrome.

        Args:
            syndrome: uint8 array, shape ``(n_detectors,)``, unpacked.

        Returns:
            ``(prediction, flag)`` where ``prediction`` is a uint8 array of
            shape ``(k,)`` and ``flag`` is ``True``/``None`` (converged) or
            ``False`` (decode failed).
        """
        raise NotImplementedError

    # ------------------------------------------------------------------ #
    # LightStim compilation. The Sinter mixin translates packed callers.
    # ------------------------------------------------------------------ #

    def compile(self, context: DecoderContext) -> CompiledDecoder:
        if self.output_type not in _OUTPUT_TYPES:
            raise ValueError(
                f"{type(self).__name__}.output_type must be one of {_OUTPUT_TYPES}, "
                f"got {self.output_type!r}. Set it as a class attribute."
            )

        prefers_batch = self._overrides("decode_batch")
        if not prefers_batch and not self._overrides("decode_single"):
            raise NotImplementedError(
                f"{type(self).__name__} must override decode_batch or decode_single."
            )

        if getattr(self, "decompose_errors", False):
            context = context.graphlike
        H, obs_matrix, priors = context.matrices
        # A second compile must not replace the solver of a live first model.
        worker = copy(self)
        if hasattr(self, "params"):
            worker.params = deepcopy(self.params)
        worker.setup(
            dem=context.dem, H=H, obs_matrix=obs_matrix, priors=priors,
            num_detectors=context.num_detectors, num_observables=context.num_observables,
        )
        return _ExternalCompiledDecoder(worker, obs_matrix, prefers_batch)

    def _overrides(self, method_name: str) -> bool:
        """True if a subclass overrides ``method_name`` (vs. the base stub)."""
        return getattr(type(self), method_name) is not getattr(
            ExternalDecoder, method_name
        )


class _ExternalCompiledDecoder:
    """Bridge the user-facing single/batch hooks and the native result type."""

    def __init__(self, decoder: ExternalDecoder, obs_matrix, prefers_batch: bool):
        self.decoder = decoder
        self.obs_matrix = obs_matrix
        self.prefers_batch = prefers_batch
        self.correction = decoder.output_type == _OUTPUT_CORRECTION
        self.width = obs_matrix.shape[1] if self.correction else obs_matrix.shape[0]

    def decode_batch(self, syndromes: np.ndarray) -> DecodeResult:
        n = len(syndromes)
        # Legacy hooks received fresh unpacked data. Some solvers use it as
        # scratch space, so isolate it from the caller and later chain stages.
        syndromes = syndromes.copy()
        if n == 0:
            values, flags = np.empty((0, self.width), np.uint8), None
        elif self.prefers_batch:
            values, flags = self.decoder.decode_batch(syndromes)
        else:
            rows, flags = [], np.ones(n, dtype=bool)
            for i, syndrome in enumerate(syndromes):
                row, success = self.decoder.decode_single(syndrome)
                # A native solver may reuse a single correction buffer.
                rows.append(np.array(row, copy=True))
                if success is not None:
                    flags[i] = success
            values = np.stack(rows)
        # ExternalDecoder has always defined None as unconditional success.
        if flags is None:
            flags = np.ones(n, dtype=bool)
        else:
            flags = np.array(flags, dtype=bool, copy=True).reshape(-1)
        values = _bits(values, (n, self.width), self.decoder.output_type)
        if not self.correction:
            return DecodeResult(values, flags)
        # Unsigned overflow preserves parity. Avoid an int64 copy of shots x faults.
        predictions = (self.obs_matrix @ values.T).T & 1
        return DecodeResult(predictions, flags, corrections=values)
