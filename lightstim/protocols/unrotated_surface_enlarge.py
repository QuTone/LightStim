"""X/Z memory through permanent enlargement of an unrotated surface code."""

from __future__ import annotations

import stim

from lightstim.noise.config import NoiseConfig
from ._unrotated_surface_resize import _UnrotatedSurfaceResizeExperiment


class UnrotatedSurfaceEnlargeExperiment(_UnrotatedSurfaceResizeExperiment):
    """Grow from a prepared square patch toward increasing x and y.

    Both distances must be odd and at least three. After ``source_rounds``
    extraction cycles, the experiment initializes only the added data and
    runs ``rounds`` target cycles, including the first growth projection.
    Preparation and final readout use the same X or Z basis. Optional noise
    covers the complete experiment, with no postselection.
    """

    def __init__(
        self,
        distance: int = 3,
        target_distance: int = 5,
        basis: str = "X",
        rounds: int = 1,
        source_rounds: int = 1,
        direction: str = "+x,+y",
        noise_params: NoiseConfig | None = None,
        noise_model: str = "circuit_level",
    ):
        super().__init__(
            distance, target_distance, basis, rounds, source_rounds, direction,
            noise_params, noise_model,
        )
        if target_distance <= distance:
            raise ValueError("target_distance must be greater than distance")
        if type(rounds) is not int or rounds < 1:
            raise ValueError("rounds must be a positive integer")
        if direction != "+x,+y":
            raise ValueError("Only direction='+x,+y' is currently supported")

    def build(self) -> stim.Circuit:
        """Build a fresh circuit and retain the source and enlarged patch views."""
        return self._build_resize("enlarge")
