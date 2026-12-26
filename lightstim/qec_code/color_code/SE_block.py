"""Syndrome extraction blocks for color-code measurement layouts.

The :class:`ColorCodeSpaceMultiplexingBlock` is the original two-ancilla circuit
on the superdense layout. The hexagonal checks use schedules from Fig. 2 of
Gidney and Jones (arXiv:2312.08813). The 4.8.8 middle-out memory follows
the Clorco circuit benchmarked in Fig. 13.
"""

from numbers import Integral

import stim

from lightstim.qec_code.color_code.midout_plan import RectangleMiddleOutPlan
from lightstim.qec_code.generic_css.bipartite_edge_coloring import color_bipartite_edges


class _ColorCodeBlockBase:
    """Minimal shared plumbing for color-code SE blocks."""

    patch_name = None

    def __init__(self, system):
        self.system = system
        self.circuit = stim.Circuit()
        self._extract_color_code_params()
        self._build_circuit()
        if not hasattr(self, "measurement_blocks"):
            self.measurement_blocks = (self.circuit,)

    def _extract_color_code_params(self):
        active = self.system.active_stabilizer_indices
        families = {
            patch.lattice_family for patch, _ in self.system.patches.values()
            if hasattr(patch, 'lattice_family') and patch._registered_stabilizer_uids & active
        }
        if len(families) > 1:
            raise ValueError("Color-code extraction requires a single active lattice family.")
        for name, (patch, _) in self.system.patches.items():
            if self.patch_name is not None and name != self.patch_name:
                continue
            if (
                hasattr(patch, "faces")
                and hasattr(patch, "tiles")
                and getattr(patch, "layout", None) in getattr(patch, "SUPPORTED_LAYOUTS", ())
                and (not families or patch._registered_stabilizer_uids & active)
            ):
                self._patch = patch
                self._faces = patch.faces
                self.layout = patch.layout
                self._local_to_global = self.system.local_to_global_map.get(name, {})
                return
        raise ValueError("No ColorCode patch found in the system.")

    def _require_layout(self, *layouts):
        if self.layout not in layouts:
            allowed = ", ".join(repr(layout) for layout in layouts)
            raise ValueError(
                f"{self.__class__.__name__} requires color-code layout "
                f"{allowed}; got {self.layout!r}."
            )

    def _g(self, local_idx):
        return self._local_to_global.get(local_idx, local_idx)

    def _tile_neighbor(self, face, basis, pos):
        tile = face["x_tile"] if basis == "X" else face["z_tile"]
        if tile.ordered_data_coords[pos] is None:
            return None
        neighbor = face["data_neighbors"][pos]
        if neighbor is None:
            return None
        _, local_idx = neighbor
        data_idx = self._g(local_idx)
        return data_idx if data_idx in self.system.data_indices else None

    def _x_neighbor(self, face, pos):
        return self._tile_neighbor(face, "X", pos)

    def _z_neighbor(self, face, pos):
        return self._tile_neighbor(face, "Z", pos)

    def _neighbor(self, face, pos):
        return self._tile_neighbor(face, "X", pos)

    def _z_ancilla(self, face):
        idx = face.get("z_ancilla_idx")
        return None if idx is None else self._g(idx)

    def _x_ancilla(self, face):
        idx = face.get("x_ancilla_idx")
        return None if idx is None else self._g(idx)

    def _append_cnot_pairs(self, pairs, *, circuit=None):
        cnot_targets = []
        for control, target in pairs:
            if control is not None and target is not None:
                cnot_targets.extend([control, target])
        if cnot_targets:
            (self.circuit if circuit is None else circuit).append(
                "CNOT",
                cnot_targets,
            )

    def _set_measurement_blocks(self, *blocks):
        self.measurement_blocks = tuple(blocks)
        self.circuit = stim.Circuit()
        for block in self.measurement_blocks:
            self.circuit += block


class _FaceExtractionBlock(_ColorCodeBlockBase):
    """Run a face schedule on one patch or on matching disjoint patches."""

    @classmethod
    def for_transversal(cls, system):
        """Extract on all blocks touched by a transversal experiment."""
        return cls(system, parallel=len(system.patches) > 1)

    def __init__(self, system, patch_name=None, *, parallel=False):
        self.patch_name = patch_name
        if not parallel:
            super().__init__(system)
            return
        if patch_name is not None or not system.patches:
            raise ValueError("Parallel extraction requires a nonempty system and no patch selector.")
        self.system = system
        # Build each schedule with its own global indices. Keep a single
        # tick per layer and a separate tracker boundary for each readout.
        schedules = [type(self)(system, name).measurement_blocks for name in system.patches]
        self._set_measurement_blocks(*(
            self._interleave(blocks) for blocks in zip(*schedules, strict=True)
        ))

    @staticmethod
    def _interleave(blocks):
        circuit = stim.Circuit()
        for layer in zip(*blocks, strict=True):
            first = layer[0]
            if any(op.name != first.name or op.tag != first.tag for op in layer):
                raise ValueError("Parallel color-code patches require matching schedules.")
            circuit.append(first)
            if first.name != "TICK":
                for op in layer[1:]:
                    circuit.append(op)
        return circuit

    def _active_ancillas(self):
        x = self.system.active_syndrome_indices_x
        z = self.system.active_syndrome_indices_z
        if self.patch_name is None:
            return x, z
        sites = set(self._local_to_global.values())
        return sorted(sites.intersection(x)), sorted(sites.intersection(z))


class ColorCodeSpaceMultiplexingBlock(_FaceExtractionBlock):
    """
    Naive space-multiplexed color-code syndrome extraction block on superdense layout.

    Uses a 7-timeslice CNOT schedule with 6 CNOT positions per stabilizer type.
    """

    # Each entry: (z_neighbor_index_or_None, x_neighbor_index_or_None).
    # Indices refer to face["data_neighbors"].
    SCHEDULE = [
        (5, None),   # Timeslice 1: Z-pos5
        (0, 5),      # Timeslice 2: Z-pos0, X-pos5
        (1, 0),      # Timeslice 3: Z-pos1, X-pos0
        (4, 1),      # Timeslice 4: Z-pos4, X-pos1
        (3, 4),      # Timeslice 5: Z-pos3, X-pos4
        (2, 3),      # Timeslice 6: Z-pos2, X-pos3
        (None, 2),   # Timeslice 7: X-pos2
    ]

    def _build_circuit(self):
        self._require_layout("superdense")
        active_x_syn_indices, active_z_syn_indices = self._active_ancillas()

        self.circuit.append("R", active_z_syn_indices)
        self.circuit.append("RX", active_x_syn_indices)
        self.circuit.append("TICK", tag="SE_start")

        for z_pos, x_pos in self.SCHEDULE:
            cnot_targets = []

            if z_pos is not None:
                for face in self._faces:
                    data_idx = self._z_neighbor(face, z_pos)
                    if data_idx is not None:
                        cnot_targets.extend([data_idx, self._z_ancilla(face)])

            if x_pos is not None:
                for face in self._faces:
                    data_idx = self._x_neighbor(face, x_pos)
                    if data_idx is not None:
                        cnot_targets.extend([self._x_ancilla(face), data_idx])

            if cnot_targets:
                self.circuit.append("CNOT", cnot_targets)
            self.circuit.append("TICK")

        self.circuit.append("M", active_z_syn_indices)
        self.circuit.append("MX", active_x_syn_indices)


class ColorCodeTimeMultiplexingBlock(_FaceExtractionBlock):
    """Naive time-multiplexed block from Fig. 2: X check then Z check."""

    ORDER = [5, 0, 1, 4, 3, 2]

    def _build_circuit(self):
        self._require_layout("triangular")
        if self._patch.lattice_family == "488":
            raise ValueError("Triangular 4.8.8 has no extraction ancillas. "
                             "Use layout='rectangle' for middle-out memory.")
        active_x_syn_indices, active_z_syn_indices = self._active_ancillas()

        x_cycle = stim.Circuit()
        x_cycle.append("RX", active_x_syn_indices)
        x_cycle.append("TICK", tag="SE_start")
        for pos in self.ORDER:
            self._append_cnot_pairs(
                (
                    (self._x_ancilla(face), self._x_neighbor(face, pos))
                    for face in self._faces
                ),
                circuit=x_cycle,
            )
            x_cycle.append("TICK")
        x_cycle.append("MX", active_x_syn_indices)

        z_cycle = stim.Circuit()
        z_cycle.append("TICK")
        z_cycle.append("R", active_z_syn_indices)
        z_cycle.append("TICK", tag="SE_start")
        for pos in self.ORDER:
            self._append_cnot_pairs(
                (
                    (self._z_neighbor(face, pos), self._z_ancilla(face))
                    for face in self._faces
                ),
                circuit=z_cycle,
            )
            z_cycle.append("TICK")
        z_cycle.append("M", active_z_syn_indices)

        self._set_measurement_blocks(x_cycle, z_cycle)


class ColorCodeBellMultiplexingBlock(_FaceExtractionBlock):
    """Bell-multiplexed ("superdense") color-code block from Fig. 2/3.

    This matches chromobius' ``superdense_color_code_X/Z`` round schedule:
    prepare an X/Z ancilla Bell pair, interact with three data directions in
    each CNOT orientation, then unprepare and measure the pair.
    """

    DATA_TO_ANCILLA_SCHEDULE = [(1, 2), (0, 3), (5, 4)]
    ANCILLA_TO_DATA_SCHEDULE = [(1, 2), (0, 3), (5, 4)]

    def _build_circuit(self):
        self._require_layout("superdense")
        # Reset and measure exactly the pairs used by the selected faces.
        # Other registered patches may not have been initialized yet.
        x_active = self.system.active_syndrome_indices_x
        z_active = self.system.active_syndrome_indices_z
        faces = [
            face for face in self._faces
            if self._x_ancilla(face) in x_active and self._z_ancilla(face) in z_active
        ]
        bell_pairs = [(self._x_ancilla(face), self._z_ancilla(face)) for face in faces]
        active_x_syn_indices = sorted(x for x, _ in bell_pairs)
        active_z_syn_indices = sorted(z for _, z in bell_pairs)

        self.circuit.append("RX", active_x_syn_indices)
        self.circuit.append("R", active_z_syn_indices)
        self.circuit.append("TICK", tag="SE_start")

        # Prepare one Bell pair per face across the two measurement ancillas.
        self._append_cnot_pairs(bell_pairs)
        self.circuit.append("TICK")

        for x_pos, z_pos in self.DATA_TO_ANCILLA_SCHEDULE:
            pairs = []
            for face in faces:
                pairs.append((self._x_neighbor(face, x_pos), self._x_ancilla(face)))
                pairs.append((self._z_neighbor(face, z_pos), self._z_ancilla(face)))
            self._append_cnot_pairs(pairs)
            self.circuit.append("TICK")

        for x_pos, z_pos in self.ANCILLA_TO_DATA_SCHEDULE:
            pairs = []
            for face in faces:
                pairs.append((self._x_ancilla(face), self._x_neighbor(face, x_pos)))
                pairs.append((self._z_ancilla(face), self._z_neighbor(face, z_pos)))
            self._append_cnot_pairs(pairs)
            self.circuit.append("TICK")

        # Bell-basis readout. Feedback is intentionally not inlined here.
        self._append_cnot_pairs(bell_pairs)
        self.circuit.append("TICK")
        self.circuit.append("MX", active_x_syn_indices)
        self.circuit.append("M", active_z_syn_indices)


class ColorCodeBellFlaggingBlock(_FaceExtractionBlock):
    """Standard flag-style color-code block from Fig. 2.

    Start the cycle with X then Z (Fig. 2 draws the Z half first). In each
    half one Bell ancilla yields the face stabilizer and the other produces
    a deterministic flag measurement.
    """

    # (Z side, X side) on the superdense grid. Each ancilla visits its
    # three nearest data neighbors, in the same order as Bell multiplexing.
    DATA_SCHEDULE = [(2, 1), (3, 0), (4, 5)]

    def _build_circuit(self):
        self._require_layout("superdense")
        active_x_syn_indices, active_z_syn_indices = self._active_ancillas()

        # X check with Z ancillas serving as flag/readout partners.
        x_cycle = stim.Circuit()
        x_cycle.append("R", active_z_syn_indices)
        x_cycle.append("RX", active_x_syn_indices)
        x_cycle.append("TICK", tag="SE_start")
        self._append_cnot_pairs(
            (
                (self._x_ancilla(face), self._z_ancilla(face))
                for face in self._faces
            ),
            circuit=x_cycle,
        )
        x_cycle.append("TICK")
        for z_side_pos, x_side_pos in self.DATA_SCHEDULE:
            pairs = []
            for face in self._faces:
                pairs.append((self._z_ancilla(face), self._z_neighbor(face, z_side_pos)))
                pairs.append((self._x_ancilla(face), self._x_neighbor(face, x_side_pos)))
            self._append_cnot_pairs(pairs, circuit=x_cycle)
            x_cycle.append("TICK")
        self._append_cnot_pairs(
            (
                (self._x_ancilla(face), self._z_ancilla(face))
                for face in self._faces
            ),
            circuit=x_cycle,
        )
        x_cycle.append("TICK")
        x_cycle.append("MX", active_x_syn_indices)
        x_cycle.append("M", active_z_syn_indices)

        # Z check with X ancillas serving as flag/readout partners.
        z_cycle = stim.Circuit()
        z_cycle.append("TICK")
        z_cycle.append("RX", active_x_syn_indices)
        z_cycle.append("R", active_z_syn_indices)
        z_cycle.append("TICK")
        self._append_cnot_pairs(
            (
                (self._x_ancilla(face), self._z_ancilla(face))
                for face in self._faces
            ),
            circuit=z_cycle,
        )
        z_cycle.append("TICK")
        for z_side_pos, x_side_pos in self.DATA_SCHEDULE:
            pairs = []
            for face in self._faces:
                pairs.append((self._z_neighbor(face, z_side_pos), self._z_ancilla(face)))
                pairs.append((self._x_neighbor(face, x_side_pos), self._x_ancilla(face)))
            self._append_cnot_pairs(pairs, circuit=z_cycle)
            z_cycle.append("TICK")
        self._append_cnot_pairs(
            (
                (self._x_ancilla(face), self._z_ancilla(face))
                for face in self._faces
            ),
            circuit=z_cycle,
        )
        z_cycle.append("TICK")
        z_cycle.append("MX", active_x_syn_indices)
        z_cycle.append("M", active_z_syn_indices)

        self._set_measurement_blocks(x_cycle, z_cycle)


class ColorCodeMiddleOutBlock(_ColorCodeBlockBase):
    """Inline-folding ("middle-out") circuit for rectangular color codes.

    One SE round contains two alternating measurement layers.  Layer A and
    layer B each end in one contiguous MX/M readout layer; together they form
    the complete physical round.  Between the readouts, the CNOT schedule
    passes through the color-code frame and exchanges which representatives
    carry the X- and Z-basis measurements.

    The 4.8.8 memory interface counts individual measurement layers,
    including the last destructive layer, as in Clorco. The reusable SE
    block itself always contains both halves of a complete cycle.
    """

    @staticmethod
    def memory_data_basis_map(patch, basis):
        plan = RectangleMiddleOutPlan.from_patch(patch)
        return plan.initial_basis_map(
            patch.data_indices,
            memory_basis=basis,
        )

    def _build_circuit(self):
        self._require_layout("rectangle")
        is_488 = self._patch.lattice_family == "488"
        if is_488:
            # The fixed fold measures the whole patch. Rebasing it against
            # a different set of checks can silently change the logical count.
            expected = self._patch._registered_stabilizer_uids
            sites = {self._g(q) for q in self._patch.data_indices}
            if (self.system.active_stabilizer_indices != expected
                    or sites & self.system.disabled_data_qubit_indices):
                raise ValueError("4.8.8 middle-out requires one complete active patch.")
        plan = RectangleMiddleOutPlan.from_patch(self._patch)
        layers = [
            [(self._g(a), self._g(b)) for a, b in layer]
            for layer in plan.cnot_layers
        ]
        x_measure = sorted(self._g(q) for q in plan.x_measure_indices)
        z_measure = sorted(self._g(q) for q in plan.z_measure_indices)
        self.data_qubits_initialized_by_block = set(x_measure) | set(z_measure)

        layer_a = stim.Circuit()
        layer_a.append("RX", z_measure)
        layer_a.append("R", x_measure)
        layer_a.append("TICK", tag="SE_start")
        for layer in layers:
            self._append_cnot_pairs(layer, circuit=layer_a)
            layer_a.append("TICK")

        layer_a.append("MX", x_measure)
        layer_a.append("M", z_measure)

        layer_b = stim.Circuit()
        layer_b.append("TICK")
        layer_b.append("RX", x_measure)
        layer_b.append("R", z_measure)
        # Tagged noise follows the public round count. In 4.8.8 each
        # measurement layer counts, including B when it precedes the tail.
        layer_b.append("TICK", tag="SE_start" if is_488 else "")
        for layer in reversed(layers):
            self._append_cnot_pairs(layer, circuit=layer_b)
            layer_b.append("TICK")

        layer_b.append("MX", z_measure)
        layer_b.append("M", x_measure)

        self._set_measurement_blocks(layer_a, layer_b)
        if is_488:
            self._layers = layers
            self._x_measure = x_measure
            self._z_measure = z_measure
            self.validate_memory = self._validate_488_memory
            self.apply_memory_rounds = self._apply_488_memory_rounds

    def _validate_488_memory(self, *, rounds, data_basis):
        if not isinstance(rounds, Integral):
            raise ValueError("4.8.8 middle-out rounds must be an integer.")
        if rounds < 2:
            raise ValueError("4.8.8 middle-out memory requires at least 2 rounds.")
        if len(self.system.patches) != 1 or set(data_basis) != {self._g(q) for q in self._patch.data_indices}:
            raise ValueError("4.8.8 middle-out memory requires a single patch.")
        passive = set(data_basis) - self.data_qubits_initialized_by_block
        bases = {data_basis[q] for q in passive}
        if (bases not in ({"X"}, {"Z"})
                or any(data_basis[q] != "Z" for q in self._x_measure)
                or any(data_basis[q] != "X" for q in self._z_measure)):
            raise ValueError("Expected a 4.8.8 middle-out X or Z memory basis map.")

    def _apply_488_memory_rounds(self, builder, *, rounds, data_basis):
        """Return the final basis map after the Clorco memory schedule.

        The last fold measures every site at once. Measuring representatives
        separately first would add an extra measurement and reset boundary.
        """
        # Clorco uses rounds - 1 partial measurements. Keep the AB pairs
        # together so Builder can compress the steady state into a REPEAT.
        pairs, extra_a = divmod(int(rounds) - 1, 2)
        if pairs:
            builder.apply_syndrome_extraction(
                self.circuit, rounds=pairs, measurement_blocks=self.measurement_blocks,
            )
        if extra_a:
            if pairs:
                builder.circuit.append("TICK")
            builder.apply_syndrome_extraction(self.measurement_blocks[0])

        # After A, reset its X/Z representatives in the same bases and
        # perform B. After B the roles reverse and the last layer is A.
        reset_x, reset_z = self._x_measure, self._z_measure
        layers = self._layers
        if extra_a:
            layers = layers[::-1]
        else:
            reset_x, reset_z = reset_z, reset_x

        builder.circuit.append("TICK")
        with builder._atomic_operation("initialize"):
            builder.circuit.append("RX", reset_x)
            builder.circuit.append("R", reset_z)
            builder.circuit.append("TICK", tag="SE_start")
            if builder.if_detector:
                builder.tracker.process_resets(builder._get_initialization_tableau(
                    reset_x, [], reset_z, builder.tracker.num_qubits,
                ))

        # The declared checks are present halfway through the six CX
        # layers. Rebase their tracked record parities without new gates.
        for start in (0, 3):
            part = stim.Circuit()
            for layer in layers[start:start + 3]:
                if len(part):
                    part.append("TICK")
                self._append_cnot_pairs(layer, circuit=part)
            builder.apply_unitary_block(part)
            if start == 0 and builder.if_detector:
                builder.tracker.rebase_stabilizers_onto_code_basis(self.system)

        final_basis = dict(data_basis)
        final_basis.update(dict.fromkeys(reset_x, "Z"))
        final_basis.update(dict.fromkeys(reset_z, "X"))
        return final_basis


class ColorCodeSurgeryBlock(_ColorCodeBlockBase):
    """Superdense extraction over every active color-code patch plus the gauged coupler checks.

    Faces run the Bell-multiplexed schedule. A face X check that a coupler extended onto ladder
    qubits gets those extra qubits as further X-type CNOTs from its X ancilla, before the Bell
    readout. Coupler checks that are not faces (Gauss-law Z, flux X) use one ancilla each in later
    layers; every extended X check acts before them on each shared qubit, so all overlaps commute.
    """

    DATA_TO_ANCILLA_SCHEDULE = ColorCodeBellMultiplexingBlock.DATA_TO_ANCILLA_SCHEDULE
    ANCILLA_TO_DATA_SCHEDULE = ColorCodeBellMultiplexingBlock.ANCILLA_TO_DATA_SCHEDULE

    def _extract_color_code_params(self):
        self.layout = "superdense"
        self._patch_faces = []
        for name, (patch, _) in self.system.patches.items():
            if hasattr(patch, "faces") and getattr(patch, "layout", None) == "superdense":
                self._patch_faces.append((patch.faces, self.system.local_to_global_map.get(name, {})))
        if not self._patch_faces:
            raise ValueError("No superdense ColorCode patch found in the system.")

    def _face_neighbor(self, face, l2g, basis, pos):
        tile = face["x_tile"] if basis == "X" else face["z_tile"]
        neighbor = face["data_neighbors"][pos]
        if tile.ordered_data_coords[pos] is None or neighbor is None:
            return None
        data_idx = l2g.get(neighbor[1], neighbor[1])
        return data_idx if data_idx in self.system.data_indices else None

    @staticmethod
    def _layers(edges):
        return color_bipartite_edges(edges) if edges else []

    def _build_circuit(self):
        x_active, z_active = set(self.system.active_syndrome_indices_x), set(self.system.active_syndrome_indices_z)
        faces = []
        for patch_faces, l2g in self._patch_faces:
            for face in patch_faces:
                x_anc, z_anc = face.get("x_ancilla_idx"), face.get("z_ancilla_idx")
                x_anc, z_anc = l2g.get(x_anc, x_anc), l2g.get(z_anc, z_anc)
                if x_anc in x_active and z_anc in z_active:
                    faces.append((face, l2g, x_anc, z_anc))
        face_x = {x_anc: {self._face_neighbor(f, l2g, "X", p) for p in range(6)} - {None} for f, l2g, x_anc, _ in faces}
        face_z = {z_anc: {self._face_neighbor(f, l2g, "Z", p) for p in range(6)} - {None} for f, l2g, _, z_anc in faces}

        extension, lone_z, lone_x = [], [], []
        for stab in self.system.active_stabilizers_x:
            syn, data = stab["syn_idx"], set(stab["data_indices"])
            if syn in face_x:
                if not face_x[syn] <= data:
                    raise ValueError(f"X check on ancilla {syn} does not contain its face.")
                extension += [(syn, q) for q in sorted(data - face_x[syn])]
            else:
                lone_x += [(syn, q) for q in sorted(data)]
        for stab in self.system.active_stabilizers_z:
            syn, data = stab["syn_idx"], set(stab["data_indices"])
            if syn in face_z:
                if data != face_z[syn]:
                    raise ValueError(f"Z check on ancilla {syn} differs from its face.")
            else:
                lone_z += [(syn, q) for q in sorted(data)]

        self.circuit.append("RX", sorted(x_active))
        self.circuit.append("R", sorted(z_active))
        self.circuit.append("TICK", tag="SE_start")
        bell = [(x_anc, z_anc) for _, _, x_anc, z_anc in faces]
        self._append_cnot_pairs(bell)
        self.circuit.append("TICK")
        for x_pos, z_pos in self.DATA_TO_ANCILLA_SCHEDULE:
            pairs = []
            for face, l2g, x_anc, z_anc in faces:
                pairs.append((self._face_neighbor(face, l2g, "X", x_pos), x_anc))
                pairs.append((self._face_neighbor(face, l2g, "Z", z_pos), z_anc))
            self._append_cnot_pairs(pairs)
            self.circuit.append("TICK")
        for x_pos, z_pos in self.ANCILLA_TO_DATA_SCHEDULE:
            pairs = []
            for face, l2g, x_anc, z_anc in faces:
                pairs.append((x_anc, self._face_neighbor(face, l2g, "X", x_pos)))
                pairs.append((z_anc, self._face_neighbor(face, l2g, "Z", z_pos)))
            self._append_cnot_pairs(pairs)
            self.circuit.append("TICK")
        for layer in self._layers(extension) + self._layers(lone_x):
            self._append_cnot_pairs(layer)
            self.circuit.append("TICK")
        for layer in self._layers(lone_z):
            self._append_cnot_pairs([(q, syn) for syn, q in layer])
            self.circuit.append("TICK")
        self._append_cnot_pairs(bell)
        self.circuit.append("TICK")
        self.circuit.append("MX", sorted(x_active))
        self.circuit.append("M", sorted(z_active))


# Backwards-compatible name used by existing callers.
ColorCodeExtractionBlock = ColorCodeSpaceMultiplexingBlock
