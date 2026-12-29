"""Post-selection utilities for detector and observable data."""
from __future__ import annotations

from typing import Callable, List, Optional

import numpy as np
import stim

from lightstim._postselection_tags import (
    POST_SELECT_TAG as DEFAULT_POST_SELECT_TAG, is_postselect_detector_tag,
)


def get_post_select_detector_indices(
    circuit: stim.Circuit,
    tag: str = DEFAULT_POST_SELECT_TAG,
) -> List[int]:
    """
    Extract detector indices that have the post-select tag.

    Recursively walks the circuit (including REPEAT blocks) and returns the
    absolute detector indices of every DETECTOR instruction carrying the given
    tag, in order of appearance.

    Args:
        circuit: Stim circuit with DETECTOR instructions.
        tag: The default "post-select" includes named "post-select:<group>"
            detectors. Any other value selects only an exact tag match.

    Returns:
        List of detector indices to use for post-selection.
    """
    indices = []
    det_count = [0]

    def _scan(circ: stim.Circuit) -> None:
        for instruction in circ:
            if isinstance(instruction, stim.CircuitRepeatBlock):
                body = instruction.body_copy()
                for _ in range(instruction.repeat_count):
                    _scan(body)
            elif instruction.name == "DETECTOR":
                inst_tag = instruction.tag
                if inst_tag == tag or (tag == DEFAULT_POST_SELECT_TAG and is_postselect_detector_tag(inst_tag)):
                    indices.append(det_count[0])
                det_count[0] += 1

    _scan(circuit)
    return indices


def get_post_select_observable_indices(
    circuit: stim.Circuit,
    tag: str = DEFAULT_POST_SELECT_TAG,
) -> List[int]:
    """Return sorted observable IDs with at least one tagged fragment.

    Selection uses the final XOR of all fragments of an ID. Repetitions
    reuse the same observable IDs, so each body needs only one visit.
    """
    indices = set()
    for instruction in circuit:
        if isinstance(instruction, stim.CircuitRepeatBlock):
            indices.update(get_post_select_observable_indices(instruction.body_copy(), tag))
        elif instruction.name == "OBSERVABLE_INCLUDE" and instruction.tag == tag:
            indices.add(int(instruction.gate_args_copy()[0]))
    return sorted(indices)


def apply_post_selection(
    det_data: np.ndarray,
    obs_data: np.ndarray,
    post_select_indices: List[int],
    post_select_observable_indices: Optional[List[int]] = None,
    *,
    soft_filter: Callable[[np.ndarray], np.ndarray] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Filter samples by post-selection: keep only rows where all
    post-select detectors AND observables are 0 (not flipped).

    Args:
        det_data: Shape (num_shots, num_detectors), binary detection events.
        obs_data: Shape (num_shots, num_observables), ground-truth observables.
        post_select_indices: Detector column indices used for post-selection.
        post_select_observable_indices: Observable column indices for post-selection.
            Shots where any of these observables is flipped are discarded.
        soft_filter: Compiled detector-only predicate on the hard survivors.
            The final decoder receives all columns of the retained rows.

    Returns:
        (filtered_det_data, filtered_obs_data) - only rows passing post-selection.
    """
    mask = np.ones(det_data.shape[0], dtype=bool)

    # An integer array containing just index 0 tests false as a boolean.
    if post_select_indices is not None and len(post_select_indices):
        mask &= np.all(det_data[:, post_select_indices] == 0, axis=1)

    if post_select_observable_indices is not None and len(post_select_observable_indices):
        mask &= np.all(obs_data[:, post_select_observable_indices] == 0, axis=1)

    if soft_filter is not None and mask.any():
        selected = det_data[mask]
        keep = np.asarray(soft_filter(selected))
        if keep.shape != (len(selected),) or keep.dtype.kind != "b":
            raise ValueError("soft_filter must return one boolean per selected shot")
        mask[mask] = keep

    return det_data[mask], obs_data[mask]
