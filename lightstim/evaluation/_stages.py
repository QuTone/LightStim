"""Resolve named hard checks and count their survivors in a single sample stream."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Literal

import numpy as np

from lightstim.ir import LIVE_BOUNDARY_TAG
from lightstim.simulation.decoder_backend.post_select import apply_post_selection

from ._records import AcceptanceAudit, BoundaryInfo, RecordIndex, validate_indices


@dataclass(frozen=True)
class DecisionStage:
    """Check a detector group at a named TICK or zero-based TICK index.

    DecisionStage("prep") checks DETECTOR[post-select:prep] at TICK[prep].
    Supply a different group name or explicit IDs via postselect_detectors.
    An empty ID sequence permits a final observable or gap decision alone.
    """

    decision_tick: str | int
    postselect_detectors: str | Sequence[int] | None = None


@dataclass(frozen=True)
class StageAudit:
    """Resolved detector IDs and record dependencies for one decision."""

    decision_tick: str | int
    boundary: BoundaryInfo
    detector_group: str | None
    postselect_detectors: tuple[int, ...]
    direct_postselection: AcceptanceAudit
    after_delivery: bool
    after_live_boundary: bool = False

    @property
    def status(self) -> Literal["ok", "violation", "unknown"]:
        if self.after_delivery or self.after_live_boundary:
            return "violation"
        return self.direct_postselection.status

    def to_dict(self) -> dict:
        data = asdict(self)
        data["status"] = self.status
        data["boundary"]["end_tick"] = self.boundary.end_tick
        return data


@dataclass(frozen=True)
class StageCounts:
    """Nested counts before final recovery. Only the last stage can apply a gap."""

    decision_tick: str | int
    entered: int
    hard_passed: int
    passed: int
    shots: int

    @property
    def rejected(self) -> int:
        return self.entered - self.passed

    @property
    def conditional_rate(self) -> float | None:
        return self.passed / self.entered if self.entered else None

    @property
    def cumulative_rate(self) -> float:
        return self.passed / self.shots

    def to_dict(self) -> dict:
        return dict(asdict(self), rejected=self.rejected, conditional_rate=self.conditional_rate,
                    cumulative_rate=self.cumulative_rate)


def resolve_stages(
    index: RecordIndex, stages: Sequence[DecisionStage], *,
    visible: range | frozenset[int] | None, delivery: int | None, observables: tuple[int, ...],
) -> tuple[tuple[StageAudit, ...], range | frozenset[int] | None]:
    """Intersect each prefix with any explicit restrictions on available records."""
    if not isinstance(stages, Sequence) or isinstance(stages, (str, bytes)):
        raise TypeError("stages must be a sequence of DecisionStage objects")
    if not stages:
        return (), visible
    groups = index.detector_groups
    live_tick = index.resolve_boundary(LIVE_BOUNDARY_TAG).tick if index.live_boundary is not None else None
    seen = set()
    audits = []
    for i, stage in enumerate(stages):
        if not isinstance(stage, DecisionStage):
            raise TypeError("Each stage must be a DecisionStage")
        boundary = index.resolve_boundary(stage.decision_tick)
        if audits and boundary.tick <= audits[-1].boundary.tick:
            raise ValueError("Decision stage boundaries must be strictly increasing")
        selection = stage.postselect_detectors
        if selection is None:
            if not boundary.tag:
                raise ValueError("Specify postselect_detectors for a stage at an untagged TICK")
            selection = boundary.tag
        group = selection if isinstance(selection, str) else None
        if group is not None:
            if group not in groups:
                raise ValueError(f"No detector group {group!r}. Expected DETECTOR[post-select:{group}]")
            ids = groups[group]
        else:
            ids = validate_indices("postselect_detectors", selection, range(len(index.detector_records)))
        if seen.intersection(ids):
            raise ValueError("A detector cannot be selected in multiple stages")
        seen.update(ids)
        n = boundary.available_measurements
        if isinstance(visible, frozenset):
            available = frozenset(m for m in visible if m < n)
        else:
            available = range(n if visible is None else min(n, len(visible)))
        audit = index._audit_for_records(
            detector_indices=ids, observable_indices=observables if i == len(stages) - 1 else (),
            available_records=available,
        )
        decision = stage.decision_tick if isinstance(stage.decision_tick, str) else boundary.tick
        audits.append(StageAudit(
            decision, boundary, group, ids, audit,
            after_delivery=delivery is not None and boundary.tick > delivery,
            after_live_boundary=live_tick is not None and boundary.tick > live_tick,
        ))
    missing = set(index.tagged_detectors) - seen
    if missing:
        raise ValueError(f"Stages omit tagged detectors, starting with D{min(missing)}")
    return tuple(audits), available


def measured_rates(audits, rows, metrics) -> list[tuple[int, float]]:
    """Convert a nested live count table to the low-level cost convention."""
    rates = []
    entered = metrics.shots
    for audit, row in zip(audits, rows, strict=True):
        if (audit.decision_tick != row.decision_tick or entered != row.entered or
                row.shots != metrics.shots or not 0 <= row.passed <= row.hard_passed <= entered):
            raise ValueError("Invalid stage counts for this evaluation")
        # A stage with no entrants contributes zero cost. Its reported rate
        # stays undefined, and the previous zero already fixes total survival.
        rates.append((audit.boundary.end_tick, row.passed / entered if entered else 1.0))
        entered = row.passed
    if entered != metrics.accepted:
        raise ValueError("Stage counts do not match live acceptance")
    return rates


class StageCounter:
    """Filter the actual sampled batch, retaining only aggregate counts."""

    def __init__(self, audits: tuple[StageAudit, ...]):
        self._audits = audits
        self._hard = [0] * len(audits)
        self._shots = self._passed = 0

    def select(self, det_data, obs_data, post_select_indices, post_select_observable_indices=None,
               *, soft_filter=None):
        self._shots += len(det_data)
        keep = np.ones(len(det_data), dtype=bool)
        for i, stage in enumerate(self._audits):
            if stage.postselect_detectors:
                keep &= ~det_data[:, stage.postselect_detectors].any(axis=1)
            if i == len(self._audits) - 1 and post_select_observable_indices:
                keep &= ~obs_data[:, post_select_observable_indices].any(axis=1)
            self._hard[i] += int(keep.sum())
        det, obs = det_data[keep], obs_data[keep]
        if soft_filter is not None:
            det, obs = apply_post_selection(det, obs, [], soft_filter=soft_filter)
        self._passed += len(det)
        return det, obs

    def counts(self) -> tuple[StageCounts, ...]:
        entered = self._shots
        rows = []
        for i, stage in enumerate(self._audits):
            hard = self._hard[i]
            passed = self._passed if i == len(self._audits) - 1 else hard
            rows.append(StageCounts(stage.decision_tick, entered, hard, passed, self._shots))
            entered = passed
        return tuple(rows)
