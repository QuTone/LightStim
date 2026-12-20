"""Logical operations on the two encoded qubits of a toric patch."""

import stim

from lightstim.ir.builder import CircuitBuilder
from lightstim.ir.operation import CSSLogicalOpSet
from lightstim.qec_code._operation_utils import require_global_patch

from .code_patch import ToricCode


class ToricCodeLogicalOpSet(CSSLogicalOpSet):
    """CSS operations and a controlled-Z within one toric block."""

    def __init__(self):
        super().__init__()
        self.name = "ToricCode"

    def in_block_cz(
        self, builder: CircuitBuilder, patch: ToricCode, noiseless: bool = False
    ) -> None:
        """Apply CZ between logical qubits 0 and 1 on an L x L torus, L >= 3.

        Implements Construction 2 of A. Holmes, arXiv:2606.13521. The L² CZ
        pairs form a matching. The phase gates on 2L of their endpoints are
        emitted in a separate tick so each physical gate can be noised.
        Pairing may require nonlocal connectivity. No extractions are implicit.
        """
        if not isinstance(patch, ToricCode):
            raise TypeError("in_block_cz requires a ToricCode patch.")
        size = patch.l_z
        if size != patch.l_x or size < 3:
            raise ValueError("in_block_cz requires a square torus of distance >= 3.")

        require_global_patch(builder, patch)
        # Dormant sites can be reused. All CZ endpoints must still belong
        # to one torus with the same local-to-global mapping.
        system = builder.system
        owners = {system.index_to_owner_map.get(q) for q in patch.data_indices}
        name = owners.pop() if len(owners) == 1 else None
        mapping = getattr(patch, "_local_to_global_map", None)
        if (
            name not in system.patches
            or mapping != system.local_to_global_map[name]
            or any(
                system.qubit_coords.get(q) != patch.qubit_coords.get(q)
                for q in patch.data_indices
            )
        ):
            raise ValueError("Use the registered toric patch returned by add_patch().")

        # ToricCode registers the full checkerboard in row-major order.
        def data(x, y):
            return mapping[y * patch.Lx + x]

        def horizontal(row, col):
            return data(2 * col + 1, 2 * row + 1)

        def vertical(row, col):
            # Both edges leave the star at (2*col, 2*row+1).
            return data(2 * col, 2 * ((row + 1) % size))

        targets = []
        for row in range(size):
            # Reflect rows, shifting the column on one side of the fold.
            # The even-size middle row belongs to the shifted side.
            shift = int(0 < row <= size // 2)
            for col in range(size):
                targets.extend((
                    horizontal(row, col),
                    vertical(-row % size, (col + shift) % size),
                ))
        block = stim.Circuit()
        block.append("CZ", targets)
        block.append("TICK")
        block.append("S", [horizontal(0, col) for col in range(size)])
        inner = (size + 1) // 2
        block.append("S_DAG", [horizontal(inner, col) for col in range(size)])
        builder.apply_unitary_block(block, noiseless=noiseless)
