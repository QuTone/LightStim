"""Compatibility imports. Prefer lightstim.evaluation for noisy T-state evaluation."""

from lightstim.evaluation import MagicStateResult, evaluate_magic_state

__all__ = ["MagicStateResult", "evaluate_magic_state"]
