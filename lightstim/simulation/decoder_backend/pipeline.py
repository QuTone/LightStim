"""Simulation pipeline: sample -> post-select -> decode -> stats."""

import multiprocessing as mp
import time
import warnings
from copy import deepcopy
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Literal, Optional, Sequence, Union

import pandas as pd
import stim

from .. import complementary_gap
from ..simulator_backend import DEFAULT_SAMPLER, SamplerBackend, compile_sampler
from .core import DecoderContext, compile_decoder
from ._accounting import count_decoded_batch, observable_ids, validate_indices, validate_targets
from .config import DecoderConfig, PipelineConfig, SimulationStats
from .post_select import apply_post_selection, get_post_select_detector_indices, get_post_select_observable_indices
from .progress import ProgressReporter, ProgressSnapshot, get_progress_logger
from .registry import _worker_factories, get_decoder
from .worker import _decode_worker_cpu


if TYPE_CHECKING:
    from lightstim.analysis.faults import FaultReport, QuantumLimits
    from lightstim.analysis.faults._scoring import BranchLoss


_BATCH_FIELDS = (
    "shots", "pre_decode_shots", "post_selected_shots", "post_selection_rate",
    "errors", "logical_error_rate", "seconds", "decoder",
)
# The result exporter derives these fields from the pipeline's shot counts.
_RESERVED_FIELDS = frozenset(_BATCH_FIELDS) | {"accepted", "rejected", "acceptance"}


class ExperimentTask:
    """Standard input for simulation: circuit + metadata."""

    def __init__(self, circuit: stim.Circuit, json_metadata: Optional[Dict[str, Any]] = None):
        self.circuit = circuit
        self.json_metadata = json_metadata or {}


class SimulationPipeline:
    """
    Batch simulation with stopping criteria and optional parallel execution.

    Set nonnegative integer max_shots and max_errors. A zero limit stops
    before the first batch. In-flight batches may overshoot max_errors.
    Both batch_size and num_workers must be positive integers.

    Use Evaluation.run for verified fixed-shot experiments. Here, omitting
    decoder_config or passing None selects PyMatching. Pass a DecoderConfig
    to change recovery or use DecoderConfig.chain to retry unresolved shots.
    Detector and raw observable selections each default to the circuit's
    post-select tags. An explicit list, including [], replaces that selection.
    Optional gap rejection runs after these checks and before final recovery.
    Use Evaluation for live record availability checks.
    """

    def __init__(
        self,
        decoder_config: Optional[Union[DecoderConfig, Sequence[DecoderConfig]]] = None,
        max_shots: int = 1_000_000,
        max_errors: int = 100,
        batch_size: int = 10_000,
        num_workers: int = 4,
        post_select_detector_indices: Optional[List[int]] = None,
        post_select_observable_indices: Optional[List[int]] = None,
        post_select_corrected_observable_indices: Optional[List[int]] = None,
        target_observable_indices: Optional[List[int]] = None,
        allow_gauge_detectors: bool = False,
        output_dir: Optional[str] = None,
        output_filename: Optional[str] = None,
        output_format: str = "csv",
        save_resume_filepath: Optional[str] = None,
        print_progress: bool = True,
        progress_enabled: Optional[bool] = None,
        progress_interval_sec: float = 10.0,
        progress_min_delta_shots: Optional[int] = None,
        progress_poll_interval_sec: float = 0.5,
        progress_output: str = "print",
        progress_logger_name: str = "lightstim.simulation.progress",
        progress_file_path: Optional[str] = None,
        progress_file_max_bytes: int = 10_000_000,
        progress_file_backup_count: int = 5,
        *,
        sampler_backend: SamplerBackend = DEFAULT_SAMPLER,
        seed: int = 0,
        observable_failure_mode: Literal["any", "parity"] = "any",
        soft_postselection: Optional["complementary_gap.GapRejection"] = None,
    ):
        # A list/tuple of configs means multi-level decoding: each stage
        # re-decodes the shots the previous stage failed on (Chen-style
        # hierarchical decoding). See decoders/chain.py.
        if isinstance(decoder_config, (list, tuple)):
            decoder_config = DecoderConfig.chain(decoder_config)
        self.config = PipelineConfig(
            max_shots=max_shots,
            max_errors=max_errors,
            batch_size=batch_size,
            num_workers=num_workers,
            decoder=decoder_config,
            post_select_detector_indices=post_select_detector_indices,
            post_select_observable_indices=post_select_observable_indices,
            post_select_corrected_observable_indices=post_select_corrected_observable_indices,
            target_observable_indices=target_observable_indices,
            allow_gauge_detectors=allow_gauge_detectors,
            output_dir=output_dir,
            output_filename=output_filename,
            output_format=output_format,
            save_resume_filepath=save_resume_filepath,
            progress_enabled=print_progress if progress_enabled is None else progress_enabled,
            progress_interval_sec=progress_interval_sec,
            progress_min_delta_shots=progress_min_delta_shots,
            progress_poll_interval_sec=progress_poll_interval_sec,
            progress_output=progress_output,
            progress_logger_name=progress_logger_name,
            progress_file_path=progress_file_path,
            progress_file_max_bytes=progress_file_max_bytes,
            progress_file_backup_count=progress_file_backup_count,
            print_progress=print_progress,
            sampler_backend=sampler_backend,
            seed=seed,
            observable_failure_mode=observable_failure_mode,
            soft_postselection=soft_postselection,
        )
        self._status_logger = None
        if self.config.progress_output in ("logging", "both"):
            self._status_logger = get_progress_logger(
                logger_name=self.config.progress_logger_name,
                file_path=self.config.progress_file_path,
                file_max_bytes=self.config.progress_file_max_bytes,
                file_backup_count=self.config.progress_file_backup_count,
            )

    def _resolve_post_select_indices(self, circuit: stim.Circuit) -> List[int]:
        """Get post-select detector indices from config or circuit tags."""
        if self.config.post_select_detector_indices is not None:
            return validate_indices(
                self.config.post_select_detector_indices, range(circuit.num_detectors),
                "post_select_detector_indices",
            )
        return get_post_select_detector_indices(circuit)

    def run(
        self,
        circuit: stim.Circuit,
        json_metadata: Optional[Dict[str, Any]] = None,
    ) -> SimulationStats:
        """Sample and score a circuit with at least one declared observable.

        Targets default to all declared observable IDs. Explicit targets must
        be distinct and declared, including when the IDs have gaps.
        """
        return self._run(circuit, json_metadata)

    def _run(self, circuit, json_metadata=None, *, select_batch=apply_post_selection) -> SimulationStats:
        """Allow a single-worker evaluation to count stages during selection."""
        self.config._validate_budget()  # Callers may modify the config between runs.
        if select_batch is not apply_post_selection and self.config.num_workers != 1:
            raise ValueError("Custom batch selection requires one worker")
        declared = set(observable_ids(circuit))
        targets = validate_targets(circuit, self.config.target_observable_indices, declared=declared)
        for name in ("post_select_observable_indices", "post_select_corrected_observable_indices"):
            values = getattr(self.config, name)
            if values is not None:
                ids = validate_indices(values, declared, name)
                if name == "post_select_corrected_observable_indices":
                    overlap = sorted(set(ids).intersection(declared if targets is None else targets))
                    if overlap:
                        warnings.warn(
                            f"Corrected postselection also filters target observables {overlap}. "
                            "Rejecting corrected flips can force the reported error rate to zero.",
                            UserWarning, stacklevel=3,
                        )
        meta = json_metadata or {}
        post_indices = self._resolve_post_select_indices(circuit)
        return self._run_custom(circuit, meta, post_indices, targets, select_batch=select_batch)

    def enumerate_faults(
        self,
        circuit: Union[stim.Circuit, str],
        *,
        max_order: int = 2,
        max_configurations: int = 5_000_000,
        witness_limit: int = 8,
        backend: Literal["auto", "clifford", "born"] = "auto",
        decoder_model: Optional[stim.DetectorErrorModel] = None,
        detector_reference: Optional[Sequence[bool]] = None,
        observable_reference: Optional[Sequence[bool]] = None,
        loss: Optional["BranchLoss"] = None,
        limits: Optional["QuantumLimits"] = None,
    ) -> "FaultReport":
        """Enumerate physical faults with this pipeline's selection and recovery.

        Clifford circuits use deterministic Stim-relative signatures. Physical
        Clifford+T text uses exact Born branches and an explicit decoder model
        when detectors or logical frame bits are present. Shot limits do not apply.
        """
        from lightstim.analysis.faults import FaultEnumerator

        if self.config.soft_postselection is not None:
            raise NotImplementedError("Fault enumeration does not yet support gap rejection")
        experiment = FaultEnumerator(
            circuit, backend=backend, decoder_config=self.config.decoder, decoder_model=decoder_model,
            allow_gauge_detectors=self.config.allow_gauge_detectors,
            post_select_detector_indices=self.config.post_select_detector_indices,
            post_select_observable_indices=self.config.post_select_observable_indices,
            post_select_corrected_observable_indices=self.config.post_select_corrected_observable_indices,
            target_observable_indices=self.config.target_observable_indices,
            detector_reference=detector_reference, observable_reference=observable_reference,
            loss=loss, limits=limits, observable_failure_mode=self.config.observable_failure_mode,
        )
        return experiment.enumerate(
            max_order=max_order, max_configurations=max_configurations, witness_limit=witness_limit,
        )

    def _warn_dem_flags(self, circuit: stim.Circuit, decoder_name: str) -> None:
        """Warn about DEM/decoder combinations that can silently affect LER."""
        if self.config.allow_gauge_detectors:
            warnings.warn(
                "allow_gauge_detectors=True permits non-deterministic detectors "
                "and sets ignore_decomposition_failures=True. Undecomposed "
                "hyperedges remain in the DEM; the decoder must support them.",
                stacklevel=4,
            )
            return

        # PyMatching requests decompose_errors=True, so Stim converts
        # decomposable hyperedges into graphlike components before compilation.

    def _run_custom(
        self,
        circuit: stim.Circuit,
        json_metadata: Dict[str, Any],
        post_select_indices: List[int],
        targets: Optional[List[int]],
        *, select_batch=apply_post_selection,
    ) -> SimulationStats:
        """Custom sampling loop with post-selection (single or multi-process)."""
        decoder = self.config.decoder._validated_copy()
        decoder_name = decoder.name
        self._warn_dem_flags(circuit, decoder_name)
        start = time.perf_counter()
        reporter = self._make_progress_reporter()
        post_observables = self.config.post_select_observable_indices
        if post_observables is None:
            post_observables = get_post_select_observable_indices(circuit)
        if self.config.num_workers <= 1:
            return self._run_custom_single(
                circuit,
                json_metadata,
                post_select_indices,
                post_observables,
                decoder,
                start,
                reporter,
                targets,
                select_batch=select_batch,
            )

        # Resolve names and validate parameters before starting any workers.
        # Only factories cross the process boundary, never native solver state.
        policy = self.config.soft_postselection
        gap_config = policy.gap.decoder if policy is not None else None
        factories = _worker_factories(
            decoder_name, decoder.backend, deepcopy(decoder.params),
            sector=(gap_config.name, gap_config.backend) if gap_config is not None else None,
        )
        # A process forked after parallel decoding inherits native thread pools
        # without their threads. Use one local context for all shared primitives.
        ctx = mp.get_context("spawn")
        shots_counter = ctx.Value("q", 0)      # reserved work (caps overshoot)
        completed_counter = ctx.Value("q", 0)  # decoded work (drives progress/stats)
        pre_decode_counter = ctx.Value("q", 0)
        post_counter = ctx.Value("q", 0)
        errors_counter = ctx.Value("q", 0)
        lock = ctx.Lock()

        procs = []
        for wid in range(self.config.num_workers):
            p = ctx.Process(
                target=_decode_worker_cpu,
                args=(
                    circuit,
                    decoder_name,
                    decoder.params,
                    decoder.backend,
                    self.config.batch_size,
                    self.config.max_shots,
                    self.config.max_errors,
                    post_select_indices,
                    post_observables,
                    self.config.post_select_corrected_observable_indices,
                    targets,
                    shots_counter,
                    post_counter,
                    errors_counter,
                    lock,
                    wid,
                    wid if decoder.backend != "cpu" else None,
                    decoder.on_decode_failure,
                    completed_counter,
                ),
                kwargs={
                    "decoder_factories": factories,
                    "pre_decode_counter": pre_decode_counter,
                    "soft_postselection": self.config.soft_postselection,
                    "allow_gauge_detectors": self.config.allow_gauge_detectors,
                    "sampler_backend": self.config.sampler_backend,
                    "seed": self.config.seed,
                    "observable_failure_mode": self.config.observable_failure_mode,
                },
            )
            p.start()
            procs.append(p)

        while any(p.is_alive() for p in procs):
            # Read all three counts at the same completed batch boundary.
            with lock:
                snapshot = self._build_snapshot(
                    shots=completed_counter.value,
                    kept=post_counter.value,
                    errors=errors_counter.value,
                    start=start,
                )
            reporter.emit(snapshot)
            time.sleep(self.config.progress_poll_interval_sec)

        for p in procs:
            p.join()
        failed_workers = [p for p in procs if p.exitcode != 0]
        if failed_workers:
            failures = ", ".join(
                f"pid={p.pid} exitcode={p.exitcode}" for p in failed_workers
            )
            raise RuntimeError(f"Simulation worker failed: {failures}")

        elapsed = time.perf_counter() - start
        final_snapshot = self._build_snapshot(
            shots=completed_counter.value,
            kept=post_counter.value,
            errors=errors_counter.value,
            start=start,
        )
        reporter.emit(final_snapshot, final=True)
        return SimulationStats(
            shots=completed_counter.value,
            pre_decode_shots=pre_decode_counter.value,
            post_selected_shots=post_counter.value,
            errors=errors_counter.value,
            seconds=elapsed,
            decoder=decoder_name,
            json_metadata=json_metadata,
        )

    def _run_custom_single(
        self,
        circuit: stim.Circuit,
        json_metadata: Dict[str, Any],
        post_select_indices: List[int],
        post_observables: List[int],
        decoder: DecoderConfig,
        start: float,
        reporter: ProgressReporter,
        targets: Optional[List[int]],
        *, select_batch=apply_post_selection,
    ) -> SimulationStats:
        """Single-threaded custom loop."""
        decoder_instance = get_decoder(decoder.name, backend=decoder.backend, **decoder.params)

        context = DecoderContext(circuit, allow_gauge_detectors=self.config.allow_gauge_detectors)
        compiled = compile_decoder(decoder_instance, context)
        policy = self.config.soft_postselection
        soft_filter = policy.compile(context) if policy is not None else None

        total_shots = 0
        pre_decode_shots = 0
        post_selected_shots = 0
        errors = 0
        batch_size = self.config.batch_size

        with compile_sampler(
            circuit,
            backend=self.config.sampler_backend,
            seed=self.config.seed,
        ) as sample:
            while total_shots < self.config.max_shots and errors < self.config.max_errors:
                det_data, obs_data = sample(min(batch_size, self.config.max_shots - total_shots))
                total_shots += det_data.shape[0]

                det_filtered, obs_filtered = select_batch(
                    det_data, obs_data, post_select_indices,
                    post_select_observable_indices=post_observables,
                    soft_filter=soft_filter,
                )
                kept = det_filtered.shape[0]
                pre_decode_shots += kept
                if kept == 0:
                    reporter.emit(
                        self._build_snapshot(
                            shots=total_shots,
                            kept=post_selected_shots,
                            errors=errors,
                            start=start,
                        )
                    )
                    continue

                batch_kept, batch_errors = count_decoded_batch(
                    obs_filtered=obs_filtered,
                    result=compiled.decode_batch(det_filtered),
                    post_select_corrected_observable_indices=(
                        self.config.post_select_corrected_observable_indices
                    ),
                    target_observable_indices=targets,
                    observable_failure_mode=self.config.observable_failure_mode,
                    on_decode_failure=decoder.on_decode_failure,
                )
                post_selected_shots += batch_kept
                errors += batch_errors
                reporter.emit(
                    self._build_snapshot(
                        shots=total_shots,
                        kept=post_selected_shots,
                        errors=errors,
                        start=start,
                    )
                )

        elapsed = time.perf_counter() - start
        reporter.emit(
            self._build_snapshot(
                shots=total_shots,
                kept=post_selected_shots,
                errors=errors,
                start=start,
            ),
            final=True,
        )
        return SimulationStats(
            shots=total_shots,
            pre_decode_shots=pre_decode_shots,
            post_selected_shots=post_selected_shots,
            errors=errors,
            seconds=elapsed,
            decoder=decoder.name,
            json_metadata=json_metadata,
        )

    def run_batch(
        self,
        tasks: List[Union[ExperimentTask, tuple]],
    ) -> pd.DataFrame:
        """Run multiple tasks, returning a DataFrame of statistics and metadata.

        Supply one ExperimentTask or (circuit, metadata) pair per item.
        A metadata key matching a statistics column raises before sampling.
        All tasks use the configured seed. For independent repeats of a
        circuit, use separate run seeds.
        """
        # Normalize to ExperimentTask
        normalized = []
        for t in tasks:
            if isinstance(t, ExperimentTask):
                normalized.append(t)
            elif isinstance(t, (list, tuple)) and len(t) == 2:
                normalized.append(ExperimentTask(*t))
            else:
                raise ValueError("Invalid task. Supply an ExperimentTask or a (circuit, metadata) pair.")

        for task in normalized:
            conflicts = _RESERVED_FIELDS.intersection(task.json_metadata)
            if conflicts:
                raise ValueError(f"json_metadata conflicts with reserved result columns: {sorted(conflicts)}")

        records = []
        for i, task in enumerate(normalized):
            self._emit_status(f"Task {i + 1}/{len(normalized)}: {task.json_metadata}")
            stats = self.run(task.circuit, task.json_metadata)
            row = {field: getattr(stats, field) for field in _BATCH_FIELDS}
            row.update(stats.json_metadata)
            records.append(row)

        df = pd.DataFrame(records)

        # Save to file if output_dir configured
        if self.config.output_dir:
            self._save_output(df)

        return df

    def _save_output(self, df: pd.DataFrame) -> str:
        """Save DataFrame to output_dir with configured format."""
        out_dir = Path(self.config.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        fname = self.config.output_filename or "sim_{timestamp}.csv"
        fname = fname.replace("{timestamp}", datetime.now().strftime("%Y%m%d_%H%M%S"))
        path = out_dir / fname

        fmt = getattr(self.config, "output_format", "csv") or "csv"
        if fmt == "csv":
            df.to_csv(path, index=False)
        elif fmt == "json":
            df.to_json(path, orient="records", indent=2)
        elif fmt == "parquet":
            df.to_parquet(path, index=False)
        else:
            df.to_csv(path, index=False)

        self._emit_status(f"Saved results to {path}")
        return str(path)

    def _make_progress_reporter(self) -> ProgressReporter:
        return ProgressReporter(
            enabled=self.config.progress_enabled,
            interval_sec=self.config.progress_interval_sec,
            min_delta_shots=self.config.progress_min_delta_shots or max(self.config.batch_size, 1),
            output=self.config.progress_output,
            logger_name=self.config.progress_logger_name,
            file_path=self.config.progress_file_path,
            file_max_bytes=self.config.progress_file_max_bytes,
            file_backup_count=self.config.progress_file_backup_count,
        )

    def _build_snapshot(
        self,
        *,
        shots: int,
        kept: int,
        errors: int,
        start: float,
    ) -> ProgressSnapshot:
        elapsed = max(0.0, time.perf_counter() - start)
        return ProgressSnapshot(
            shots_total=shots,
            shots_kept=kept,
            errors_total=errors,
            elapsed_sec=elapsed,
            max_shots=self.config.max_shots,
            max_errors=self.config.max_errors,
        )

    def _emit_status(self, message: str) -> None:
        if not self.config.progress_enabled:
            return
        if self.config.progress_output in ("print", "both"):
            print(message)
        if self.config.progress_output in ("logging", "both") and self._status_logger is not None:
            self._status_logger.info(message)
