from collections.abc import Iterator
from decimal import Decimal
from math import isfinite
from numbers import Real

import stim
from typing import List, Optional, Set
from .config import NOISE_RATES, NoiseConfig
# Import your defined rules
from .rules import (
    NoiseRule,
    MomentNoiseRule,
    DepolarizeAfterGate,
    GeneralPauliAfterGate,
    FlipBeforeMeasurement,
    FlipAfterReset,
    FlipAfterResetFiltered,
    FlipAfterYResetFiltered,
    TaggedIdling,
    MomentIdling,
)


class _UnsupportedMomentRepeat(Exception):
    """Signals that exact moment noise requires expanding a REPEAT block."""


def _check_probability(name, rate):
    if (isinstance(rate, bool) or not isinstance(rate, (Real, Decimal))
            or (isinstance(rate, Decimal) and not rate.is_finite())
            or not 0 <= rate <= 1):
        raise ValueError(f"{name} must be a finite probability in [0, 1]")


class _FallbackIdling(TaggedIdling):
    """Use depolarizing idle noise only when both biased rates are off."""

    def apply(self, instruction, config, active_qubits):
        if instruction.name == "TICK" and (config.get("p_idle_x") or config.get("p_idle_z")):
            return [], []
        return super().apply(instruction, config, active_qubits)


def _separate_reused_targets(
    circuit: stim.Circuit,
) -> Iterator[stim.CircuitInstruction | stim.CircuitRepeatBlock]:
    """Keep noise between sequential operations fused into one Stim instruction."""
    for item in circuit:
        if isinstance(item, stim.CircuitInstruction):
            gate = stim.gate_data(item.name)
            if (gate.is_single_qubit_gate or gate.is_two_qubit_gate) and (
                gate.is_unitary or gate.is_reset or gate.produces_measurements
            ):
                qubits = [t.value for t in item.targets_copy() if t.is_qubit_target]
                if len(set(qubits)) < len(qubits):
                    for group in item.target_groups():
                        yield stim.CircuitInstruction(item.name, group, item.gate_args_copy(), tag=item.tag)
                    continue
        yield item


class NoiseInjector:
    """
    Injects noise into a circuit based on a NoiseModel using a set of NoiseRules.
    """
    def __init__(self, model: NoiseConfig):
        self.model = model
        self._probability_names = NOISE_RATES
        self.rules: List[NoiseRule] = []
        self.moment_rules: List[MomentNoiseRule] = []

    def add_rule(self, rule: NoiseRule):
        self.rules.append(rule)

    def add_moment_rule(self, rule: MomentNoiseRule):
        """Add a rule that needs all operations in a TICK-delimited moment."""
        self.moment_rules.append(rule)

    def _needs_moment_boundaries(self) -> bool:
        # A disabled idle channel must not force expansion of compact repeats.
        # Custom rules (including subclasses) may have their own activation logic.
        return any(
            type(rule) is not MomentIdling or self.model.get(rule.param_name) > 0
            for rule in self.moment_rules
        )

    def _append_moment_noise(
        self,
        noisy_circuit: stim.Circuit,
        moment: List[stim.CircuitInstruction],
        boundary: Optional[stim.CircuitInstruction] = None,
    ) -> None:
        for rule in self.moment_rules:
            for instruction in rule.apply(moment, self.model, boundary):
                noisy_circuit.append(instruction)

    @staticmethod
    def _moment_has_physical_operation(
        moment: List[stim.CircuitInstruction],
    ) -> bool:
        return any(MomentIdling._operated_qubits(item) for item in moment)

    @classmethod
    def _repeat_boundary_shape(
        cls,
        body: stim.Circuit,
    ) -> tuple[Optional[stim.CircuitInstruction], bool]:
        """Return the leading TICK and whether the body has a physical suffix."""
        leading_tick = None
        suffix: List[stim.CircuitInstruction] = []
        for index, item in enumerate(body):
            if isinstance(item, stim.CircuitRepeatBlock):
                raise _UnsupportedMomentRepeat(
                    "Moment-aware idle noise does not support nested REPEAT blocks"
                )
            if index == 0 and item.name == "TICK":
                leading_tick = item
            if item.name == "TICK":
                suffix = []
            else:
                suffix.append(item)
        return leading_tick, cls._moment_has_physical_operation(suffix)

    def inject_noise(
        self,
        circuit: stim.Circuit,
        active_qubits: Set[int] = None,
    ) -> stim.Circuit:
        """Return a noisy circuit while preserving compact safe REPEAT blocks.

        Some valid Stim repeat bodies join one physical moment across iteration
        boundaries. If that topology cannot carry exact moment noise while
        remaining compressed, the circuit is flattened before injection.

        Standard rates and the built-in XZ channels must be finite probabilities.
        Missing standard rates or None mean zero. Custom rules own their parameters.
        """
        # Check the current values before rules can skip negative or NaN rates
        # as if the corresponding channels were switched off.
        for name in self._probability_names:
            _check_probability(name, self.model.get(name, 0.0))

        if active_qubits is None:
            active_qubits = set()

        if self._needs_moment_boundaries() and any(
            isinstance(item, stim.CircuitRepeatBlock) for item in circuit
        ):
            trial_active_qubits = set(active_qubits)
            try:
                result = self._inject_noise(circuit, trial_active_qubits)
            except _UnsupportedMomentRepeat:
                return self._inject_noise(circuit.flattened(), active_qubits)
            active_qubits.clear()
            active_qubits.update(trial_active_qubits)
            return result

        return self._inject_noise(circuit, active_qubits)

    def _append_repeat(
        self,
        output: stim.Circuit,
        block: stim.CircuitRepeatBlock,
        active_qubits: Set[int],
        suppress_first_idle: bool = False,
    ) -> None:
        """Keep a distinct first iteration when it has different tagged idle noise."""
        before = active_qubits.copy()
        body = block.body_copy()
        first = self._inject_noise(body, active_qubits, _suppress_first_tick_idle=suppress_first_idle)
        changed = before ^ active_qubits
        if block.repeat_count > 1 and changed and any(
            isinstance(rule, TaggedIdling) and self.model.get(rule.param_name) > 0
            and not changed.isdisjoint(rule.target_qubits) for rule in self.rules
        ):
            # Each touched qubit leaves the body in the state set by its last
            # reset or measurement. All subsequent iterations share that input.
            rest = self._inject_noise(body, active_qubits, _suppress_first_tick_idle=suppress_first_idle)
            if rest != first:
                output.append(stim.CircuitRepeatBlock(1, first, tag=block.tag))
                output.append(stim.CircuitRepeatBlock(block.repeat_count - 1, rest, tag=block.tag))
                return
        output.append(stim.CircuitRepeatBlock(block.repeat_count, first, tag=block.tag))

    def _inject_noise(
        self,
        circuit: stim.Circuit,
        active_qubits: Set[int],
        *,
        _suppress_first_tick_idle: bool = False,
    ) -> stim.Circuit:
        # Insert noise
        noisy_circuit = stim.Circuit()
        moment: List[stim.CircuitInstruction] = []
        suppress_next_empty_tick_idle = _suppress_first_tick_idle
        for item in _separate_reused_targets(circuit):
            # Handle repeat blocks recursively
            if isinstance(item, stim.CircuitRepeatBlock):
                if not self._needs_moment_boundaries():
                    self._append_repeat(noisy_circuit, item, active_qubits)
                    continue
                if suppress_next_empty_tick_idle:
                    raise _UnsupportedMomentRepeat(
                        "A REPEAT suffix with operations must be followed by TICK"
                    )
                leading_tick, has_physical_suffix = self._repeat_boundary_shape(
                    item.body_copy()
                )
                has_physical_prefix = self._moment_has_physical_operation(moment)
                if leading_tick is None and has_physical_suffix:
                    raise _UnsupportedMomentRepeat(
                        "A REPEAT body must begin or end at a TICK boundary"
                    )
                if leading_tick is None and has_physical_prefix:
                    raise _UnsupportedMomentRepeat(
                        "Moment-aware idle noise requires a TICK between operations "
                        "and a following REPEAT block"
                    )
                if leading_tick is not None and not has_physical_suffix:
                    if has_physical_prefix:
                        raise _UnsupportedMomentRepeat(
                            "Cannot preserve a REPEAT whose leading TICK closes "
                            "a non-empty outer moment but whose body has no "
                            "physical suffix"
                        )
                elif leading_tick is not None:
                    # The body's first TICK closes the outer moment on its first
                    # iteration. Later iterations close the physical suffix,
                    # whose idle channel is emitted at the end of the body.
                    self._append_moment_noise(
                        noisy_circuit,
                        moment,
                        leading_tick,
                    )
                moment = []
                self._append_repeat(
                    noisy_circuit, item, active_qubits,
                    suppress_first_idle=leading_tick is not None and has_physical_suffix,
                )
                suppress_next_empty_tick_idle = has_physical_suffix
            elif isinstance(item, stim.CircuitInstruction):
                # Moment-aware rules need to see the complete set of operations
                # before the boundary itself is emitted.
                if item.name == "TICK":
                    if suppress_next_empty_tick_idle:
                        if self._moment_has_physical_operation(moment):
                            raise _UnsupportedMomentRepeat(
                                "A REPEAT suffix must be followed directly by TICK"
                            )
                        suppress_next_empty_tick_idle = False
                    else:
                        self._append_moment_noise(noisy_circuit, moment, item)
                    moment = []
                else:
                    if (
                        suppress_next_empty_tick_idle
                        and self._moment_has_physical_operation([item])
                    ):
                        raise _UnsupportedMomentRepeat(
                            "A REPEAT suffix must be followed directly by TICK"
                        )
                    moment.append(item)

                # --- Tracking active qubits ---
                if item.name in {"R", "RX", "RY", "MR", "MRX", "MRY"}:
                    # Add newly initialized qubits to active_qubits (use index not stim.target_rec)
                    for t in item.targets_copy():
                        if t.is_qubit_target:
                            active_qubits.add(t.value)
                
                # Apply rules to the instruction
                pre_accum, post_accum = [], []
                for rule in self.rules:
                    pre, post = rule.apply(item, self.model, active_qubits)
                    pre_accum.extend(pre)
                    post_accum.extend(post)
                for inst in pre_accum: noisy_circuit.append(inst)
                noisy_circuit.append(item)
                for inst in post_accum: noisy_circuit.append(inst)

                # A destructive measurement ends the qubit's active lifetime.
                # Measure-reset gates intentionally remain active.
                if item.name in {"M", "MX", "MY", "MZ"}:
                    for target in item.targets_copy():
                        if target.is_qubit_target:
                            active_qubits.discard(target.value)

                # Concern about the order of rules applying to the same instruction, generating different noise sequences.
                # Since we only consider Pauli error, changing the order of the noise sequence only potentially brings a -1 global phase,
                # which is not physically observable.
        self._append_moment_noise(noisy_circuit, moment)
        return noisy_circuit

    # =========================================================================
    # Factory: Compose Rules into for Noise Injector for Standard Error Models
    # =========================================================================

    @classmethod
    def from_code_capacity(cls, config: NoiseConfig, data_qubit_indices: List[int]) -> 'NoiseInjector':
        """
        Model 1: Code Capacity
        - Noise: Only Idling noise on data qubits before Syndrome Extraction (SE).
        - Rule: TaggedIdling
        """
        injector = cls(config)
        
        # 1. Data qubit noise: Apply p_idle (depolarizing) to data qubits when TICK["SE_start"] is encountered
        injector.add_rule(TaggedIdling(
            target_qubits=data_qubit_indices,
            param_name="p_idle",
            tag="SE_start"
        ))
        
        return injector

    @classmethod
    def from_phenomenological(cls, config: NoiseConfig, data_qubit_indices: List[int]) -> 'NoiseInjector':
        """
        Model 2: Phenomenological
        - Noise: Code Capacity (Idling) + Measurement Error.
        - Rules: TaggedIdleRule, FlipBeforeMeasurement
        """
        injector = cls(config)
        
        # 1. Data qubit noise
        injector.add_rule(TaggedIdling(
            target_qubits=data_qubit_indices,
            param_name="p_idle",
            tag="SE_start"
        ))
        
        # 2. Measurement error (Readout flip)
        injector.add_rule(FlipBeforeMeasurement(param_name="p_meas"))
        
        return injector

    @classmethod
    def from_circuit_level(cls, config: NoiseConfig, data_qubit_indices: List[int]) -> 'NoiseInjector':
        """
        Model 3: Standard Circuit-level (Depolarizing)
        - Noise: Gates (1Q/2Q), Measurement, Reset, and Idling (depolarizing before SE on data qubits).
        - Rules: All standard depolarizing/flip rules.
        """
        injector = cls(config)
        
        # 1. Idling (optional context-aware noise before SE)
        injector.add_rule(TaggedIdling(
            target_qubits=data_qubit_indices,
            param_name="p_idle",
            tag="SE_start"
        ))
        
        injector._add_standard_circuit_level_rules()

        return injector

    @classmethod
    def from_circuit_level_with_idling(
        cls,
        config: NoiseConfig,
        qubit_indices: List[int],
    ) -> 'NoiseInjector':
        """Circuit-level noise with idle depolarization after every moment.

        At each TICK, ``p_idle`` is applied once to every qubit in
        ``qubit_indices`` that has no unitary, reset, or measurement operation.
        This includes empty moments. A non-empty final moment without a trailing
        TICK is also covered. Moments containing only ``noiseless``-tagged
        operations are left noiseless.

        Unlike :meth:`from_circuit_level`, this model does not add the older
        ``SE_start``-tagged data-idle channel. The five rates remain
        independently configurable. Repeat layouts whose moments cross
        iteration boundaries are flattened to preserve exact semantics.
        """
        injector = cls(config)
        # A sweep can change p_idle between calls, including from zero.
        injector.add_moment_rule(MomentIdling(
            target_qubits=qubit_indices,
            param_name="p_idle",
        ))
        injector._add_standard_circuit_level_rules()
        return injector

    def _add_standard_circuit_level_rules(self) -> None:
        """Add the gate, measurement, and reset rules shared by CL models."""
        # 1. Measurement & Reset
        self.add_rule(FlipBeforeMeasurement(param_name="p_meas"))
        self.add_rule(FlipAfterReset(param_name="p_reset"))
        
        # 2. 1-Qubit Gates
        self.add_rule(DepolarizeAfterGate(
            target_gates=["H", "X", "Y", "Z", "S", "S_DAG"],
            param_name="p_1q",
            noise_op="DEPOLARIZE1"
        ))
        
        # 3. 2-Qubit Gates
        self.add_rule(DepolarizeAfterGate(
            target_gates=["CX", "CY", "CZ", "SWAP", "CNOT", "SQRT_ZZ", "SQRT_ZZ_DAG"],
            param_name="p_2q",
            noise_op="DEPOLARIZE2"
        ))

    @classmethod
    def from_XZ_biased(cls, config: NoiseConfig, data_qubit_indices: List[int]) -> 'NoiseInjector':
        """
        Model 4: Bit/Phase-flip (Biased Circuit-level)
        - Noise: Similar to circuit-level, but uses GeneralPauliAfterGate for gates.
        - Assumption: User provides 'p_1q_x', 'p_1q_z', etc. in model.custom_params.
        """
        injector = cls(config)

        injector._probability_names += (
            "p_1q_x", "p_1q_z", "p_2q_x", "p_2q_z", "p_idle_x", "p_idle_z",
        )
        # 1. Resolve the biased channels and fallback on every injection.
        qubits = tuple(data_qubit_indices)
        injector.add_rule(TaggedIdling(qubits, "p_idle_x", "SE_start", "X_ERROR"))
        injector.add_rule(TaggedIdling(qubits, "p_idle_z", "SE_start", "Z_ERROR"))
        injector.add_rule(_FallbackIdling(qubits, "p_idle", "SE_start"))

        # 2. Measurement & Reset (Using standard flip rules)
        injector.add_rule(FlipBeforeMeasurement(param_name="p_meas"))
        injector.add_rule(FlipAfterReset(param_name="p_reset"))

        # 3. Biased 1-Qubit Gate Noise
        # Separate X_ERROR + Z_ERROR for consistency with 2Q gate treatment.
        injector.add_rule(DepolarizeAfterGate(
            target_gates=["H", "R", "RX", "RY", "RZ", "X", "Y", "Z", "S", "S_DAG"],
            param_name="p_1q_x",
            noise_op="X_ERROR"
        ))
        injector.add_rule(DepolarizeAfterGate(
            target_gates=["H", "R", "RX", "RY", "RZ", "X", "Y", "Z", "S", "S_DAG"],
            param_name="p_1q_z",
            noise_op="Z_ERROR"
        ))

        # 4. Biased 2-Qubit Gate Noise
        # Independent X_ERROR + Z_ERROR on each qubit after 2Q gates.
        # Using separate X_ERROR/Z_ERROR instead of PAULI_CHANNEL_1/2 avoids
        # Stim's DEM composite-error symptom limit.
        two_qubit_gates = ["CX", "CZ", "SWAP", "SQRT_ZZ", "SQRT_ZZ_DAG"]
        injector.add_rule(DepolarizeAfterGate(
            target_gates=two_qubit_gates,
            param_name="p_2q_x",
            noise_op="X_ERROR"
        ))
        injector.add_rule(DepolarizeAfterGate(
            target_gates=two_qubit_gates,
            param_name="p_2q_z",
            noise_op="Z_ERROR"
        ))

        return injector

    @staticmethod
    def compute_XZ_biased_params(
        p_1q: float,
        p_2q: float,
        p_meas: float,
        p_reset: float,
        eta: float,
        p_idle: float = 0.0,
    ) -> NoiseConfig:
        """
        Compute NoiseConfig for XZ-biased noise model from physical error rates and bias ratio.

        Treats X and Z errors as independent channels on each qubit.
        - 1-qubit gates: p_x = eta * p_z, p_x + p_z = p_1q.
        - 2-qubit gates: each qubit independently gets X/Z errors with the same
          bias ratio. Per-qubit rates satisfy: 2*(p_x + p_z) ≈ p_2q (small-p approx).

        Args:
            p_1q:  Total 1-qubit gate error rate.
            p_2q:  Total 2-qubit gate error rate.
            p_meas: Measurement error rate (symmetric flip).
            p_reset: Reset error rate (symmetric flip).
            eta:   Finite nonnegative bias ratio p_X / p_Z (>1 means X-biased, <1 means Z-biased).
            p_idle: Optional idle error budget split into biased X/Z channels.

        Returns:
            NoiseConfig with custom_params filled for from_XZ_biased().
        """
        p_meas = 0.0 if p_meas is None else p_meas
        p_reset = 0.0 if p_reset is None else p_reset
        for name, value in (("p_1q", p_1q), ("p_2q", p_2q), ("p_meas", p_meas),
                            ("p_reset", p_reset), ("p_idle", p_idle)):
            _check_probability(name, value)
        if (isinstance(eta, bool) or not isinstance(eta, (Real, Decimal))
                or not isfinite(eta) or eta < 0):
            raise ValueError("eta must be a finite nonnegative bias ratio")

        # Avoid rounding small rates to zero in low-precision NumPy scalars.
        eta = float(eta)
        def split(rate):
            rate = float(rate)
            return rate * (eta / (1 + eta)), rate / (1 + eta)

        p_1q_x, p_1q_z = split(p_1q)
        # Two independent per-qubit channels share the two-qubit budget.
        p_2q_x, p_2q_z = split(float(p_2q) / 2)
        p_idle_x, p_idle_z = split(p_idle)

        return NoiseConfig(
            p_meas=p_meas,
            p_reset=p_reset,
            p_idle=0.0,
            custom_params={
                "p_1q_x": p_1q_x,
                "p_1q_z": p_1q_z,
                "p_2q_x": p_2q_x,
                "p_2q_z": p_2q_z,
                "p_idle_x": p_idle_x,
                "p_idle_z": p_idle_z,
            },
        )
    
    # =========================================================================
    # Compose Rules into for Noise Injector for Custom Error Models
    # =========================================================================
