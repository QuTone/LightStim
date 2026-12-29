"""Evaluate annotated circuits and verify protocol deliveries."""

from lightstim.simulation.complementary_gap import ComplementaryGap, GapRejection

from ._classification import ClassificationReport, ClassificationViolation, RoleCoverage
from ._completeness import CompletenessReport, MissingParity, ParityRelation
from ._delivery import DeliveryContext, FramedPauli, LogicalIntentReport
from ._evaluation import CausalityReport, Evaluation, EvaluationMetrics, EvaluationResult, VerificationReport
from ._fault_tolerance import FaultToleranceReport, verify_fault_tolerance
from ._intent import LogicalIntent, StateFidelity
from ._intent_verification import verify_logical_intent
from ._magic_state import MagicStateMetrics, MagicStateResult, evaluate_magic_state
from ._spaces import EquivalenceReport, SpaceComparison, SpaceWitness
from ._records import AcceptanceAudit, BoundaryInfo, RecordIndex, RecordViolation
from ._resources import ResourceCost, ResourceEstimate
from ._stages import DecisionStage, StageAudit, StageCounts

__all__ = [
    "Evaluation", "EvaluationMetrics", "EvaluationResult", "VerificationReport",
    "CausalityReport", "FaultToleranceReport", "verify_fault_tolerance",
    "MagicStateMetrics", "MagicStateResult", "evaluate_magic_state",
    "LogicalIntent", "StateFidelity",
    "DeliveryContext", "FramedPauli", "LogicalIntentReport", "verify_logical_intent",
    "ComplementaryGap", "GapRejection",
    "ResourceCost", "ResourceEstimate",
    "BoundaryInfo", "DecisionStage", "StageAudit", "StageCounts",
    "AcceptanceAudit", "RecordIndex", "RecordViolation",
    "CompletenessReport", "MissingParity", "ParityRelation",
    "ClassificationReport", "ClassificationViolation", "RoleCoverage",
    "EquivalenceReport", "SpaceComparison", "SpaceWitness",
]
