"""Configuration dataclasses for the decoder backend pipeline."""

import math
import warnings
from copy import deepcopy
from dataclasses import dataclass, field, replace
from numbers import Integral, Real
from typing import Any, Dict, List, Literal, Mapping, Optional, Sequence

from .. import complementary_gap
from ..simulator_backend import DEFAULT_SAMPLER, SAMPLER_BACKENDS, SamplerBackend


def normalize_decoder(name: str, backend: str | None = None) -> tuple[str, str]:
    """Separate a CLI decoder name from its backend, translating legacy names."""
    if name in ("cpu_bposd", "gpu_bposd"):
        legacy_backend = name.split("_", 1)[0]
        if backend is not None and backend != legacy_backend:
            raise ValueError(f"{name!r} conflicts with backend {backend!r}")
        warnings.warn(
            f"{name!r} is deprecated. Use --decoder bposd --backend {legacy_backend}.",
            FutureWarning, stacklevel=2,
        )
        return "bposd", legacy_backend
    if name == "nv-qldpc-decoder":
        if backend not in (None, "gpu"):
            raise ValueError(f"{name!r} requires backend 'gpu', got {backend!r}")
        return name, "gpu"
    return name, backend or "cpu"


@dataclass
class DecoderConfig:
    """Choose a registered recovery algorithm, backend and failure policy.

    For a decoder that flags unresolved predictions, "error" counts them as
    errors, "discard" excludes them from scoring and "ignore" trusts them.
    Use DecoderConfig.chain for retries before applying the last policy.
    """

    name: str  # e.g. 'pymatching', 'bposd', 'nv-qldpc-decoder'
    backend: Literal["cpu", "gpu", "fpga"] = "cpu"
    params: Dict[str, Any] = field(default_factory=dict)
    # Policy for shots an ExternalDecoder flags as failed (flag=False):
    #   "error"   -- count the shot as a logical error (default; pessimistic)
    #   "discard" -- herald the failure: drop the shot from the denominator
    #   "ignore"  -- trust whatever prediction was returned anyway
    # Has no effect on decoders that never emit failure flags.
    on_decode_failure: Literal["error", "discard", "ignore"] = "error"

    def __post_init__(self):
        self.backend = self.backend.lower()
        if self.backend not in ("cpu", "gpu", "fpga"):
            raise ValueError(f"backend must be 'cpu', 'gpu', or 'fpga', got {self.backend}")
        if self.on_decode_failure not in ("error", "discard", "ignore"):
            raise ValueError(
                "on_decode_failure must be 'error', 'discard', or 'ignore', "
                f"got {self.on_decode_failure!r}"
            )

    def _validated_copy(self) -> "DecoderConfig":
        """Snapshot mutable settings and recheck the current failure policy."""
        return replace(self, params=deepcopy(self.params))

    @classmethod
    def _from_value(cls, decoder: "str | DecoderConfig") -> "DecoderConfig":
        """Resolve a named decoder or snapshot a config for a task or gap."""
        if isinstance(decoder, str):
            return cls(decoder)
        if not isinstance(decoder, cls):
            raise TypeError("decoder must be a name or DecoderConfig")
        return decoder._validated_copy()

    @classmethod
    def from_spec(cls, decoder: Mapping[str, Any]) -> "DecoderConfig":
        """Construct one stage or a fallback chain from an experiment decoder section."""
        from lightstim.config.loader import _validate

        spec = deepcopy(dict(decoder))
        stages = spec.get("chain", [spec])
        if isinstance(stages, list):
            for stage in stages:
                if (
                    isinstance(stage, dict)
                    and stage.get("name") in ("cpu_bposd", "gpu_bposd", "nv-qldpc-decoder")
                    and ("backend" not in stage or isinstance(stage["backend"], str))
                ):
                    stage["name"], stage["backend"] = normalize_decoder(stage["name"], stage.get("backend"))
        _validate(spec, "decoder")
        if "chain" in spec:
            return cls.chain([cls(**stage) for stage in spec["chain"]])
        return cls(**spec)

    @classmethod
    def chain(cls, configs: Sequence[Any]) -> "DecoderConfig":
        """Fold several decoder configs into one multi-level "chain" config.

        Stage k+1 re-decodes only the shots stage k flagged as failed (see
        ``decoders/chain.py``); a stage's own ``on_decode_failure`` is
        superseded by that escalation, and the *last* config's policy becomes
        the chain's policy for shots no stage can resolve. Entries may be
        DecoderConfigs, ``{"name", "backend", "params"}`` dicts, or names.
        """
        configs = list(configs)
        if not configs:
            raise ValueError("DecoderConfig.chain needs at least one decoder config")
        if len(configs) == 1 and isinstance(configs[0], DecoderConfig):
            return configs[0]
        last = configs[-1]
        if isinstance(last, DecoderConfig):
            policy = last.on_decode_failure
        elif isinstance(last, dict):
            policy = last.get("on_decode_failure", "error")
        else:
            policy = "error"
        return cls("chain", params={"stages": configs}, on_decode_failure=policy)


def _budget_int(name: str, value: int, *, allow_zero: bool = False) -> int:
    """Accept integer counts, including NumPy integers, without truncation."""
    if isinstance(value, bool) or not isinstance(value, Integral) or value < (0 if allow_zero else 1):
        limit = "nonnegative" if allow_zero else "positive"
        raise ValueError(f"{name} must be a {limit} integer")
    return int(value)


@dataclass
class PipelineConfig:
    """Configuration for the simulation pipeline."""

    max_shots: int = 1_000_000
    max_errors: int = 100
    batch_size: int = 10_000
    num_workers: int = 4
    decoder: Optional[DecoderConfig] = None
    post_select_detector_indices: Optional[List[int]] = None
    post_select_observable_indices: Optional[List[int]] = None
    post_select_corrected_observable_indices: Optional[List[int]] = None
    target_observable_indices: Optional[List[int]] = None  # None = all observables
    allow_gauge_detectors: bool = False
    output_dir: Optional[str] = None
    output_filename: Optional[str] = None
    output_format: Literal["csv", "json", "parquet"] = "csv"
    save_resume_filepath: Optional[str] = None
    progress_enabled: bool = True
    progress_interval_sec: float = 10.0
    progress_min_delta_shots: Optional[int] = None
    progress_poll_interval_sec: float = 0.5
    progress_output: Literal["print", "logging", "both"] = "print"
    progress_logger_name: str = "lightstim.simulation.progress"
    progress_file_path: Optional[str] = None
    progress_file_max_bytes: int = 10_000_000
    progress_file_backup_count: int = 5
    print_progress: bool = True
    sampler_backend: SamplerBackend = DEFAULT_SAMPLER
    seed: int = field(default=0, kw_only=True)
    observable_failure_mode: Literal["any", "parity"] = field(default="any", kw_only=True)
    soft_postselection: Optional["complementary_gap.GapRejection"] = field(default=None, kw_only=True)

    def _validate_budget(self) -> None:
        self.max_shots = _budget_int("max_shots", self.max_shots, allow_zero=True)
        self.max_errors = _budget_int("max_errors", self.max_errors, allow_zero=True)
        self.batch_size = _budget_int("batch_size", self.batch_size)
        self.num_workers = _budget_int("num_workers", self.num_workers)
        for name in ("progress_interval_sec", "progress_poll_interval_sec"):
            value = getattr(self, name)
            if not isinstance(value, Real) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")

    def __post_init__(self):
        self._validate_budget()
        if self.soft_postselection is not None:
            if not isinstance(self.soft_postselection, complementary_gap.GapRejection):
                raise TypeError("soft_postselection must be a GapRejection")
        if type(self.seed) is not int or not 0 <= self.seed < 2**64:
            raise ValueError("seed must be an unsigned 64-bit integer")
        if self.observable_failure_mode not in ("any", "parity"):
            raise ValueError("observable_failure_mode must be 'any' or 'parity'")
        if self.sampler_backend not in SAMPLER_BACKENDS:
            choices = " or ".join(map(repr, SAMPLER_BACKENDS))
            raise ValueError(f"sampler_backend must be {choices}, got {self.sampler_backend!r}")
        if self.decoder is None:
            self.decoder = DecoderConfig("pymatching")
        elif not isinstance(self.decoder, DecoderConfig):
            raise TypeError("decoder must be a DecoderConfig or None")
        if self.save_resume_filepath is not None:
            warnings.warn(
                "save_resume_filepath is ignored. SimulationPipeline starts a fresh run "
                "and does not write checkpoints.",
                UserWarning, stacklevel=2,
            )
        if self.output_filename is None and self.output_dir is not None:
            self.output_filename = "sim_{timestamp}.csv"
        if not self.print_progress:
            # Backward compatibility: existing callers use print_progress as master switch.
            self.progress_enabled = False
        if self.progress_min_delta_shots is None:
            self.progress_min_delta_shots = max(self.batch_size, 10_000)
        if self.progress_output not in ("print", "logging", "both"):
            raise ValueError(
                "progress_output must be 'print', 'logging', or 'both', "
                f"got {self.progress_output!r}"
            )


@dataclass
class SimulationStats:
    """Statistics from a single simulation run.

    pre_decode_shots counts shots passing hard filters and optional gap
    rejection. post_selected_shots counts those still scored after decoding,
    including any corrected observable filters and decoder failure policy.
    """

    shots: int
    post_selected_shots: int
    errors: int
    seconds: float
    decoder: str
    json_metadata: Dict[str, Any]
    pre_decode_shots: Optional[int] = None

    @property
    def post_selection_rate(self) -> Optional[float]:
        """Fraction scored, undefined when there were no attempts."""
        if self.shots == 0:
            return None
        return self.post_selected_shots / self.shots

    @property
    def logical_error_rate(self) -> Optional[float]:
        """Logical errors per scored shot, undefined when none were scored."""
        if self.post_selected_shots == 0:
            return None
        return self.errors / self.post_selected_shots

    def ler_interval(self, z: float = 1.96) -> tuple[float, float] | None:
        """Wilson score interval for the error probability among scored shots.

        Return None if no shots were scored. The default z gives a nominal
        95% interval for a fixed number of independent Bernoulli trials.
        Stopping on the observed error count can change coverage.
        """
        return _wilson_interval(self.errors, self.post_selected_shots, z)

    def ler_error_bar(self, z: float = 1.96) -> float | None:
        """Half the Wilson interval width, or None when no shots were scored.

        Use ler_interval() for endpoints. The interval is generally asymmetric
        about the measured logical error rate.
        """
        bounds = self.ler_interval(z)
        return None if bounds is None else (bounds[1] - bounds[0]) / 2


def _wilson_interval(errors: int, n: int, z: float = 1.96) -> tuple[float, float] | None:
    """Compute the binomial score interval using the scored denominator."""
    if not math.isfinite(z) or z <= 0:
        raise ValueError("z must be finite and positive")
    if not 0 <= errors <= n:
        raise ValueError("Expected 0 <= errors <= scored shots")
    if n == 0:
        return None
    z2 = z * z
    scale = n + z2
    center = (errors + z2 / 2) / scale
    radius = z * math.sqrt(errors * (1 - errors / n) + z2 / 4) / scale
    low = 0.0 if errors == 0 else max(0.0, center - radius)
    high = 1.0 if errors == n else min(1.0, center + radius)
    return low, high
