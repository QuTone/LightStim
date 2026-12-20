"""Z-Z lattice surgery between two color-code patches, for any odd distance.

The two patches face each other along their base edges, the compute patch mirrored (y -> -y). The
coupler gauges the logical Z_A Z_B measurement over a ladder of 3d - 2 new data qubits.
The ladder checks use 3d - 1 additional syndrome qubits.

* ``rail_a`` / ``rail_b``: d - 1 qubits between consecutive base qubits of each patch, and ``rung``:
  d qubits between the two patches. All start in |+>.
* Gauss-law checks ``A_v = Z_v Z_rung[v] Z_rail[v-1] Z_rail[v]``, one per base qubit of each patch.
  Their product over both patches is Z_A Z_B, so the merge outcome is its parity.
* Flux checks ``X_rail_a X_rail_b X_rung[i] X_rung[i+1]`` on the d - 1 ladder squares.
* Every X check touching the base edge is extended along the rails so it still commutes with the
  Gauss-law checks.

Splitting measures all ladder qubits in X (``apply_mid_data_readout``, which keeps the tracker's
merged -> original X check transition detectors) and restores the original checks. A path of
gauging qubits has distance 1 against timelike faults; the ladder does not.
"""

from lightstim.ir.coupler import LogicalCouplerProtocol


class ColorCodeZZSurgeryCoupler(LogicalCouplerProtocol):
    """Gauged Z_A Z_B measurement between two facing color-code patches (see the module docstring).

    Register with ``system.register_coupler(ColorCodeZZSurgeryCoupler(), patch_names=[lower, upper])``
    where ``lower`` is mirrored (``mirrored=True``) and ``upper`` offset above it so the base
    edges face each other with free rows between them.
    """

    EXPECTED_PATCH_COUNT = 2

    def __init__(self):
        super().__init__(name_prefix="color_zz")

    @staticmethod
    def _base(patch):
        z = next(op for op in patch.logical_ops if op["type"] == "Z")
        return sorted((patch.qubit_coords[i] for i in z["pauli"]), key=lambda c: c[0])

    def _build_coupler_geometry(self, cp, patches, **params):
        lower, upper = patches
        if any(getattr(patch, "layout", None) != "superdense" for patch in patches):
            raise ValueError("The surgery coupler requires superdense color-code patches.")
        base_lower, base_upper = self._base(lower), self._base(upper)
        if [c[0] for c in base_lower] != [c[0] for c in base_upper]:
            raise ValueError("The two patches' base edges must be aligned in x.")
        n = len(base_lower)
        y_lower, y_upper = base_lower[0][1], base_upper[0][1]
        step = (y_upper - y_lower) / 4
        midpoints = [(a[0] + b[0]) / 2 for a, b in zip(base_lower, base_lower[1:])]
        mid_y = (y_lower + y_upper) / 2
        rail_lower = [cp.snap_coord((x, y_lower + step)) for x in midpoints]
        rail_upper = [cp.snap_coord((x, y_upper - step)) for x in midpoints]
        rung = [cp.snap_coord((x, mid_y)) for x, _ in base_lower]
        for coord in rail_lower + rail_upper + rung:
            cp.add_qubit(*coord, role="data")

        for i in range(n):  # Gauss-law checks on both patches
            for base, rail, y_anc in (
                (base_lower, rail_lower, y_lower + step / 2),
                (base_upper, rail_upper, y_upper - step / 2),
            ):
                support = {base[i]: "Z", rung[i]: "Z"}
                if i > 0:
                    support[rail[i - 1]] = "Z"
                if i < n - 1:
                    support[rail[i]] = "Z"
                syn = cp.snap_coord((base[i][0], y_anc))
                cp.add_qubit(*syn, role="syndrome_z")
                cp.stabilizers.append({"pauli": support, "type": "Z", "syn_coord": syn})

        for i in range(n - 1):  # flux checks on the ladder squares
            syn = cp.snap_coord((midpoints[i], mid_y))
            cp.add_qubit(*syn, role="syndrome_x")
            cp.stabilizers.append({
                "pauli": {rail_lower[i]: "X", rail_upper[i]: "X", rung[i]: "X", rung[i + 1]: "X"},
                "type": "X",
                "syn_coord": syn,
            })

        for patch, base, rail in ((lower, base_lower, rail_lower), (upper, base_upper, rail_upper)):
            position = {coord: k for k, coord in enumerate(base)}
            for stab in patch.stabilizers:
                if stab["type"] != "X":
                    continue
                support = {patch.qubit_coords[i]: "X" for i in stab["pauli"]}
                touching = sorted(position[c] for c in support if c in position)
                if not touching:
                    continue
                if len(touching) % 2:
                    raise ValueError("An X check touches an odd number of base-edge qubits.")
                for lo, hi in zip(touching[::2], touching[1::2]):
                    for k in range(lo, hi):
                        support[rail[k]] = "X"
                cp.stabilizers.append({"pauli": support, "type": "X", "syn_coord": stab["syn_coord"]})
                cp.conflicting_stabilizer_coords.add(stab["syn_coord"])


__all__ = ["ColorCodeZZSurgeryCoupler"]
