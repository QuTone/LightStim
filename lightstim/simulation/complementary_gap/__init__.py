"""Optional soft information from two constrained logical hypotheses."""

from ._model import ComplementaryGap, CompiledComplementaryGap
from ._rejection import GapRejection
from ._result import GapResult

__all__ = ["ComplementaryGap", "CompiledComplementaryGap", "GapRejection", "GapResult"]
