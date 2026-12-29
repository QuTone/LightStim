import logging
from numbers import Integral

import stim
from typing import Type, Literal, Optional, Any, Dict, Sequence

from lightstim.ir._recording import _HasAtomicOperations
from lightstim.ir.builder import CircuitBuilder
from lightstim.ir.qec_system import QECSystem
from lightstim.ir.tracker import SyndromeTracker
from lightstim.noise.config import NoiseConfig

class MemoryExperiment(_HasAtomicOperations):
    """
    Orchestrates a Quantum Memory Experiment.
    
    This class acts as the 'Director':
    1. Initializes the System and Tracker.
    2. Uses CircuitBuilder to layout the circuit (Init -> SE Loops -> Readout).
    3. Injects Noise using the configured strategy.
    """

    def __init__(self,
                 qec_system: Optional[Any] = None,
                 extraction_block_class: Optional[Type] = None,
                 rounds: int = 2,
                 noise_params: Optional[NoiseConfig] = None,
                 noise_model: Optional[str] = 'circuit_level',
                 basis: Literal['X', 'Y', 'Z'] = 'Z',
                 if_detector: bool = True,
                 se_block_kwargs: Optional[dict] = None,
                 z_only: bool = False,
                 data_basis_map: Optional[Dict[int, str]] = None,
                 qec_patch: Optional[Any] = None,
                 patch_name: str = 'memory',
                 *,
                 live_boundary: bool = False,
                 round_end_tags: Optional[Sequence[Optional[str]]] = None,
                 postselect_groups: Optional[Sequence[Optional[str]]] = None):
        """
        Args:
            qec_system: An existing system configuration. Mutually exclusive with
                `qec_patch`.
            qec_patch: A single patch to place into a new QECSystem. This is the
                concise interface for one-patch memory experiments.
            patch_name: Name used when placing `qec_patch` into the new system.
            live_boundary: Mark the TICK before final data readout for a
                postselection audit. The default preserves the original circuit.
            round_end_tags: One optional TICK name per standard extraction
                round. With live_boundary, the last entry must be None or
                "live-boundary". No time layers are added.
            postselect_groups: One optional detector group name per standard
                extraction round. None entries leave the original tags intact.
            extraction_block_class: The class used to generate the SE circuit chunk.
                If omitted, a patch-provided default is used when present,
                otherwise GenericCSSColorationExtractionBlock is used.
            rounds: Nonnegative integer number of QEC rounds. For 4.8.8 middle-out memory this
                counts Clorco measurement layers, including final readout (>= 2).
            noise_params: Parameters for noise injection.
            noise_model: Strategy string ('code_capacity', 'phenomenological', etc.)
            basis: Memory basis to preserve ('X', 'Y', or 'Z'). Ignored when data_basis_map
                is provided — the per-qubit map then fully determines both the
                initialization and readout bases.
            if_detector: If True, emit DETECTOR and OBSERVABLE_INCLUDE instructions.
            se_block_kwargs: Extra keyword arguments passed to extraction_block_class constructor.
                e.g. {'scheduling': 'parallel'} for RotatedSurfaceCodeExtractionBlock.
            z_only: If True, only Z-ancilla measurements emit DETECTOR instructions.
                Produces a smaller DEM matching Z-basis-only decoding (e.g. gong_circuit style).
            data_basis_map: Optional per-qubit init/readout basis override, mapping
                GLOBAL data qubit index -> 'X' | 'Y' | 'Z'. Keys must be exactly the
                system's data qubit indices, so generate it AFTER system.add_patch()
                (e.g. xzzx_memory_basis(system, basis) for the XZZX surface code,
                whose mixed X/Z checks need a checkerboard of bases to be
                deterministic). By default readout uses this map too. A folded
                memory can adjust the representative bases at the last layer.
                If omitted, use the block's memory basis map when available,
                otherwise the uniform `basis`. Incompatible with z_only=True.
        """
        self._log = logging.getLogger(__name__)
        if (qec_system is None) == (qec_patch is None):
            raise ValueError("Provide exactly one of 'qec_system' or 'qec_patch'.")
        if isinstance(rounds, bool) or not isinstance(rounds, Integral) or rounds < 0:
            raise ValueError("rounds must be a nonnegative integer")

        self.basis = str(basis).upper()
        if self.basis not in ('X', 'Y', 'Z'):
            raise ValueError(f"basis must be 'X', 'Y', or 'Z'; got {basis!r}")

        self.patch = None
        self.patch_name = None
        if qec_patch is not None:
            qec_system = QECSystem()
            qec_system.add_patch(qec_patch, name=patch_name)
            self.patch = qec_system.patches[patch_name][0]
            self.patch_name = patch_name

        self.system = qec_system
        self.block_class = (
            extraction_block_class or self._infer_extraction_block_class()
        )

        # Use the same mixed-basis preparation for either one-patch entry point.
        basis_map_factory = getattr(self.block_class, "memory_data_basis_map", None)
        if data_basis_map is None and basis_map_factory is not None and len(qec_system.patches) == 1:
            name, (patch, _) = next(iter(qec_system.patches.items()))
            # An existing system with a caller-selected, nondefault block
            # retains its original initialization and validation behavior.
            default_block = getattr(patch, "default_extraction_block_class", None)
            uses_default = (
                isinstance(default_block, type) and isinstance(self.block_class, type)
                and issubclass(self.block_class, default_block)
            )
            if qec_patch is not None or uses_default:
                local_to_global = qec_system.local_to_global_map[name]
                data_basis_map = {
                    local_to_global[q]: b for q, b in basis_map_factory(patch, self.basis).items()
                }

        if data_basis_map is not None:
            if z_only:
                raise ValueError(
                    "data_basis_map is incompatible with z_only=True: the z_only "
                    "readout path reconstructs detectors assuming a uniform Z-basis "
                    "data measurement."
                )
            data_basis_map = {q: str(b).upper() for q, b in data_basis_map.items()}
            bad = sorted({b for b in data_basis_map.values() if b not in ('X', 'Y', 'Z')})
            if bad:
                raise ValueError(f"data_basis_map values must be 'X', 'Y' or 'Z'; got {bad}")
        self.data_basis_map = data_basis_map
        self.rounds = int(rounds)
        self.live_boundary = live_boundary
        for name, labels in (("round_end_tags", round_end_tags),
                             ("postselect_groups", postselect_groups)):
            if labels is not None and (not isinstance(labels, Sequence)
                                       or isinstance(labels, str) or len(labels) != rounds):
                raise ValueError(f"{name} requires one name per round")
        self.round_end_tags = None if round_end_tags is None else tuple(round_end_tags)
        self.postselect_groups = None if postselect_groups is None else tuple(postselect_groups)
        self.noise_params = noise_params
        self.noise_model = noise_model
        self.se_block_kwargs = se_block_kwargs or {}
        self.z_only = z_only

        # Internal state
        self.builder: Optional[CircuitBuilder] = None
        self.tracker: Optional[SyndromeTracker] = None
        self.if_detector = if_detector

    def build(self) -> stim.Circuit:
        """
        Constructs the full, noisy Stim circuit for the experiment.
        """
        # 1. Setup
        num_qubits = len(self.system.qubit_coords)
        num_logicals = self.system.num_logicals
        
        self.tracker = SyndromeTracker(num_qubits=num_qubits, expected_num_logicals=num_logicals)
        self.builder = CircuitBuilder(tracker=self.tracker, system_config=self.system, if_detector=self.if_detector)

        # 2. Coordinate Definitions
        # ----------------------------------------------------------------------
        self._log.debug("Writing coordinates...")
        self.builder.write_coordinates()

        # 3. Syndrome-Extraction Unit Cell
        # ----------------------------------------------------------------------
        # Build the physical unit cell before initialization because some
        # spacetime protocols prepare a subset of data qubits in the first
        # reset layer of the extraction block itself.
        self._log.debug("Building syndrome extraction unit cell...")
        se_block = self.block_class(self.system, **self.se_block_kwargs)

        # 4. Initialization
        # ----------------------------------------------------------------------
        # Initialize Data Qubits in the target memory basis.
        # The Tracker will automatically register the initial stabilizers.
        self._log.debug("Initializing...")
        data_indices = [self.system.index_map[coord] for coord in self.system.data_coords]
        if self.data_basis_map is not None:
            missing = set(data_indices) - self.data_basis_map.keys()
            extra = self.data_basis_map.keys() - set(data_indices)
            if missing or extra:
                raise ValueError(
                    f"data_basis_map keys must be exactly the system's data qubit indices "
                    f"(missing: {sorted(missing)}, unexpected: {sorted(extra)}). "
                    "Generate the map AFTER system.add_patch(), e.g. "
                    "xzzx_memory_basis(system, basis)."
                )
            data_basis = dict(self.data_basis_map)
        else:
            data_basis = {q: self.basis for q in data_indices}
        block_initialized_data = set(
            getattr(se_block, "data_qubits_initialized_by_block", ())
        )
        unexpected_block_initialized_data = (
            block_initialized_data - set(data_indices)
        )
        if unexpected_block_initialized_data:
            raise ValueError(
                "An extraction block may initialize only data qubits in this "
                "memory experiment; got unexpected indices "
                f"{sorted(unexpected_block_initialized_data)}."
            )
        init_dict = {
            qubit: qubit_basis
            for qubit, qubit_basis in data_basis.items()
            if qubit not in block_initialized_data
        }
        # Check block-specific boundaries before activating the caller's sites.
        validate_memory = getattr(se_block, "validate_memory", None)
        if validate_memory is not None:
            validate_memory(rounds=self.rounds, data_basis=data_basis)
        self.builder.initialize(init_dict=init_dict, n=num_qubits)
        self.system.active_qubit_indices.update(data_indices)

        # 5. Syndrome Extraction Loop
        # ----------------------------------------------------------------------
        self._log.debug("Building syndrome extraction rounds...")
        # A block with a folded terminal layer can end its schedule at
        # the joint data readout and supply the corresponding basis map.
        apply_memory_rounds = getattr(se_block, "apply_memory_rounds", None)
        if apply_memory_rounds is not None:
            if self.round_end_tags is not None or self.postselect_groups is not None:
                raise ValueError("Round annotations require a standard extraction schedule")
            measurements = apply_memory_rounds(
                self.builder, rounds=self.rounds, data_basis=data_basis,
            )
        else:
            self.builder.apply_syndrome_extraction(
                circuit_chunk=se_block.circuit,
                rounds=self.rounds,
                z_only=self.z_only,
                measurement_blocks=getattr(se_block, "measurement_blocks", None),
                end_tag=self.round_end_tags,
                postselect_group=self.postselect_groups,
            )
            measurements = dict(data_basis)

        # 6. Final Readout
        self._log.debug("Measuring data qubits...")
        self.builder.apply_data_readout(
            final_measurements=measurements, z_only=self.z_only, live_boundary=self.live_boundary,
        )

        # 7. Noise Injection
        # ----------------------------------------------------------------------
        # Finally, wrap the clean topological circuit with the requested noise model.
        if self.noise_params is not None:
            self._log.debug("Injecting noise...")
            noisy_circuit = self.builder.build_noisy_circuit(
                noise_params=self.noise_params,
                noise_model=self.noise_model
            )
            return noisy_circuit
        else:
            return self.builder.to_stim_circuit()

    def _infer_extraction_block_class(self) -> Type:
        defaults = set()
        for patch, _ in self.system.patches.values():
            block_class = getattr(patch, "default_extraction_block_class", None)
            if block_class is not None:
                defaults.add(block_class)

        if len(defaults) == 1:
            return defaults.pop()
        if len(defaults) > 1:
            raise ValueError(
                "Multiple patch default extraction blocks are present. "
                "Pass extraction_block_class explicitly."
            )

        from lightstim.qec_code.generic_css import GenericCSSColorationExtractionBlock
        return GenericCSSColorationExtractionBlock

    # Log Helper Functions
