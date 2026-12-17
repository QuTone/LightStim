"""X/Z memory through permanent contraction of an unrotated surface code."""

from __future__ import annotations

import stim

from lightstim.noise.config import NoiseConfig
from ._unrotated_surface_resize import _UnrotatedSurfaceResizeExperiment


class UnrotatedSurfaceShrinkExperiment(_UnrotatedSurfaceResizeExperiment):
    """Shrink a prepared square patch, retaining the minimum-coordinate corner.

    Both distances must be odd and at least three. After ``source_rounds``
    extraction cycles, the experiment measures the removed data and runs
    ``rounds`` optional extraction cycles on the smaller patch. The final
    X or Z observable accounts for the measurement-dependent Pauli frame.
    Optional noise covers the complete experiment, with no postselection.
    """

    def __init__(
        self,
        distance: int = 5,
        target_distance: int = 3,
        basis: str = "X",
        rounds: int = 0,
        source_rounds: int = 1,
        direction: str = "-x,-y",
        noise_params: NoiseConfig | None = None,
        noise_model: str = "circuit_level",
    ):
        super().__init__(
            distance, target_distance, basis, rounds, source_rounds, direction,
            noise_params, noise_model,
        )
        if target_distance >= distance:
            raise ValueError("target_distance must be smaller than distance")
        if type(rounds) is not int or rounds < 0:
            raise ValueError("rounds must be a nonnegative integer")
        if direction != "-x,-y":
            raise ValueError("Only direction='-x,-y' is currently supported")

    def build(self) -> stim.Circuit:
        """Build a fresh circuit and retain the source and smaller patch views."""
        return self._build_resize("shrink")
