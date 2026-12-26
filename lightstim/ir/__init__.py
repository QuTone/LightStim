"""Shared circuit annotations for construction and analysis."""

from .trace import AtomicOperationRecord, AtomicOperationTrace, PhysicalGate, capture_builders

__all__ = ["AtomicOperationRecord", "AtomicOperationTrace", "PhysicalGate",
           "capture_builders", "LIVE_BOUNDARY_TAG"]

LIVE_BOUNDARY_TAG = "live-boundary"
