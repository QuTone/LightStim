"""Optional soft information from two constrained logical hypotheses."""

from ._model import CompiledComplementaryGap, ComplementaryGap
from ._rejection import GapRejection
from ._result import GapResult, compute_gap

__all__ = ["CompiledComplementaryGap", "ComplementaryGap", "GapRejection", "GapResult", "compute_gap"]
