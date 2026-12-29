"""
PQRMLogicalOpSet: Hypercube encoding for PQRM code.

Matches processing/pqrm_code.py encode_state logic:
- Diagonal initialization (bin_wt split: X_state vs Z_state vs prepared)
- m CNOT layers with TICK between init and each layer
- CNOT direction: Z -> (control, target)=(i,j); X -> (j,i)
"""

from typing import Literal, Optional
import stim

from lightstim.ir.operation import CSSLogicalOpSet
from lightstim.ir.qec_patch import QECPatch
from lightstim.ir.builder import CircuitBuilder

from .pqrm_patch import PQRMPatch, int2bin, bin_wt


def _data_map(builder, patch, patch_name):
    """Return original hypercube labels mapped to circuit indices exactly once."""
    system = builder.system
    name = getattr(patch, "_registered_patch_name", None)
    if name is not None and patch_name is not None and name != patch_name:
        raise ValueError("patch_name does not match the registered PQRM patch")
    if name is None:
        name = patch_name

    # add_patch retains a local copy and returns a global view. Only the
    # original template lacks a name, and several blocks may share it.
    if name is None:
        if not system.patches:
            return {i: i for i in patch.data_indices}
        matches = [
            key for key, (local, _) in system.patches.items()
            if isinstance(local, PQRMPatch) and local.data_indices == patch.data_indices
        ]
        if len(matches) != 1:
            raise ValueError("Pass patch_name or the global PQRM patch returned by add_patch()")
        name = matches[0]
    if name not in system.patches:
        raise ValueError(f"Unknown PQRM patch_name {name!r}")
    local = system.patches[name][0]
    mapping = system.local_to_global_map[name]
    if not isinstance(local, PQRMPatch) or not local.data_indices.issubset(mapping):
        raise ValueError("Expected a registered PQRM patch with a complete data mapping")
    # If a global view was passed back into add_patch, the stored keys
    # are already remapped. Their binary weights are not vertex labels.
    if getattr(local, "_local_to_global_map", None) is not None:
        raise ValueError("Register each block from a local PQRM template, not a global patch view")
    data = {i: mapping[i] for i in local.data_indices}
    view = getattr(patch, "_local_to_global_map", None)
    expected = local.data_indices if view is None else set(data.values())
    if (
        patch.data_indices != expected
        or (view is not None and view != mapping)
        or any(system.index_to_owner_map.get(q) != name for q in data.values())
    ):
        raise ValueError("PQRM data qubits do not match the registered patch")
    return data


# -----------------------------------------------------------------------------
# PQRMLogicalOpSet
# -----------------------------------------------------------------------------

class PQRMLogicalOpSet(CSSLogicalOpSet):
    """
    Logical operation set for PQRM code.
    Implements hypercube encoding for |0⟩ (Z) and |+⟩ (X) logical states.
    """

    def __init__(self):
        super().__init__()
        self.name = "PQRM"

    def hypercube_encode(
        self,
        builder: CircuitBuilder,
        patch: QECPatch,
        target_state: Literal["Z", "X", "Y"],
        patch_name: Optional[str] = None,
    ) -> None:
        """
        Encode logical |0⟩ (Z), |+⟩ (X), or |i⟩ (Y) via hypercube encoding.

        Matches processing/pqrm_code.py encode_state:
        1. Diagonal initialization: bin_wt(i) <= rx -> |+⟩, bin_wt(i) >= m-rz -> |0⟩, else depends on target
        2. TICK after init
        3. m CNOT layers, each with TICK after
        4. CNOT direction: Z uses (i,j), X uses (j,i)

        Args:
            builder: CircuitBuilder to append gates.
            patch: Original PQRMPatch or global view returned by add_patch().
            target_state: "Z" for |0⟩, "X" for |+⟩, "Y" for |i⟩ (encode |+⟩ then S on all data).
            patch_name: Required when several registrations match a local template.
        """
        if target_state == "Y":
            self.hypercube_encode(builder, patch, "X", patch_name)
            self.transversal_s(builder, patch, patch_name)
            return

        m = patch.m
        rx, rz = patch.rx, patch.rz
        N = 2 ** m
        l2g = _data_map(builder, patch, patch_name)
        local_data = sorted(l2g)

        # --- 1. Diagonal initialization (matches pqrm_code.py 234-268) ---
        X_state_indices: list = []
        Z_state_indices: list = []

        if target_state == "Z":
            for i in local_data:
                if bin_wt(i) <= rx:
                    X_state_indices.append(i)
                else:
                    Z_state_indices.append(i)
        else:  # target_state == "X"
            for i in local_data:
                if bin_wt(i) <= rz:
                    Z_state_indices.append(i)
                else:
                    X_state_indices.append(i)

        # Map to global indices and build init_dict
        init_dict = {l2g[i]: "X" for i in X_state_indices}
        init_dict.update({l2g[i]: "Z" for i in Z_state_indices})
        builder.initialize(init_dict=init_dict, n=builder.system.num_qubits)

        # TICK after init (matches pqrm_code.py line 269)
        builder.circuit.append("TICK")

        with builder._atomic_operation("unitary_block"):
            # --- 2. m CNOT layers, each followed by TICK (matches pqrm_code.py 272-293) ---
            for t in range(m):
                sep = 2 ** t
                cnot_targets: list = []

                for i in local_data:
                    j = i + sep
                    if int2bin(i, m)[-1 - t] != 0:
                        continue
                    if j >= N:
                        continue
                    if j not in l2g:
                        continue

                    gi, gj = l2g[i], l2g[j]
                    cnot_targets.extend([gi, gj] if target_state == "Z" else [gj, gi])

                if cnot_targets:
                    cnot_layer = stim.Circuit()
                    cnot_layer.append("CNOT", cnot_targets)
                    builder.circuit += cnot_layer
                    builder.tracker.process_unitary_block(cnot_layer)

                builder.circuit.append("TICK")

    def prepare_logical_z(
        self, builder: CircuitBuilder, patch: QECPatch, patch_name: Optional[str] = None
    ) -> None:
        """Prepare logical |0⟩ via hypercube encoding."""
        self.hypercube_encode(builder, patch, target_state="Z", patch_name=patch_name)

    def prepare_logical_x(
        self, builder: CircuitBuilder, patch: QECPatch, patch_name: Optional[str] = None
    ) -> None:
        """Prepare logical |+⟩ via hypercube encoding."""
        self.hypercube_encode(builder, patch, target_state="X", patch_name=patch_name)

    def prepare_logical_y(
        self, builder: CircuitBuilder, patch: QECPatch, patch_name: Optional[str] = None
    ) -> None:
        """Prepare logical |i⟩ via hypercube encoding + S on all data."""
        self.hypercube_encode(builder, patch, target_state="Y", patch_name=patch_name)

    def transversal_s(
        self, builder: CircuitBuilder, patch: QECPatch, patch_name: Optional[str] = None
    ) -> None:
        """Logical S via transversal physical S_DAG on all data qubits."""
        self._apply_transversal_gate(builder, patch, "S_DAG", patch_name)

    def transversal_s_dag(
        self, builder: CircuitBuilder, patch: QECPatch, patch_name: Optional[str] = None
    ) -> None:
        """Logical S_DAG via transversal physical S on all data qubits."""
        self._apply_transversal_gate(builder, patch, "S", patch_name)

    def _apply_transversal_gate(
        self, builder: CircuitBuilder, patch: QECPatch, gate: str,
        patch_name: Optional[str] = None
    ) -> None:
        """Apply a single-qubit gate transversally on all data qubits."""
        l2g = _data_map(builder, patch, patch_name)
        data_indices = [l2g[i] for i in sorted(l2g)]
        if data_indices:
            gate_circuit = stim.Circuit()
            gate_circuit.append(gate, data_indices)
            with builder._atomic_operation("unitary_block"):
                builder.circuit += gate_circuit
                builder.circuit.append("TICK")
                builder.tracker.process_unitary_block(gate_circuit)
