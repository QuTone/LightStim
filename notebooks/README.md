# notebooks/

Demonstration notebooks for LightStim protocols. Each notebook corresponds to a
protocol in `lightstim/protocols/` and shows:

1. A **protocol diagram** (small scale: d=3, 1-2 SE rounds)
2. Optionally, a **small numerical result** (hardcoded d=3/5, not a full sweep)

Sweep experiments belong in `benchmarks/`, not here.

## Decoder tutorials

These walkthroughs live in [tutorials](../tutorials/README.md) and use a
distance-3 memory experiment.

- [Combine decoders, confidence and postselection](../tutorials/how-to-combine-decoders.ipynb) compares two gap solvers and traces retries through a chain.
- [Add a decoder to LightStim](../tutorials/how-to-add-new-decoders.ipynb) implements a native plugin, a sector solver and adapters for existing libraries.

## Directory structure

```
notebooks/
├── CrossLS/          Surface–PQRM lattice surgery
├── LogicalCircuits/  Bell teleportation, GHZ prep, magic-state distillation
├── LogicalOps/       Single-qubit logical gates, lattice surgery, state injection
├── Memory/           Memory experiments across all supported QEC codes
└── System/           Framework internals: QECSystem API, code info
```

## Notebook index

### CrossLS/

| Notebook | Protocol | Description |
|---|---|---|
| `cross_ls.ipynb` | `lightstim/protocols/cross_ls/` | Surface ↔ PQRM lattice surgery; detector slices and small LER sweep |

### LogicalCircuits/

| Notebook | Protocol | Description |
|---|---|---|
| `bell_teleportation.ipynb` | `protocols/bell_teleportation.py` | Bell-state teleportation via TG, ZZ-LS, XX-LS |
| `ghz_state_prep.ipynb` | `protocols/ghz.py` | Multi-patch GHZ state preparation |
| `ls_distillation.ipynb` | `protocols/ls_distillation.py` | Steane 7-to-1 \|Y⟩ distillation (LS variant) |
| `tg_distillation.ipynb` | `protocols/tg_distillation.py` | 7-to-1 \|Y⟩ distillation (TG/PQRM hypercube variant) |

### LogicalOps/

| Notebook | Protocol | Description |
|---|---|---|
| `logical_CNOT_LS.ipynb` | `protocols/cnot_ls.py` | Logical CNOT via lattice surgery (ZZ + XX) |
| `logical_CNOT_trans.ipynb` | `protocols/cnot_trans.py` | Transversal CNOT between two surface-code patches |
| `logical_H_S.ipynb` | `protocols/fold_transversal.py` | Fold-transversal H and S gates |
| `logical_S_rotated.ipynb` | `protocols/rotated_logical_s.py` | Mid-cycle dynamical S; two-way and noiseless-Y one-way diagrams |
| `rotated_surface_enlarge.ipynb` | `protocols/rotated_surface_enlarge.py` | Minimal rotated-patch enlargement with a full-circuit operation-and-detector diagram |
| `rotated_surface_shrink.ipynb` | `protocols/rotated_surface_shrink.py` | Minimum-corner rotated-patch shrink by removed-data measurement, with an executed full-circuit operation-and-detector diagram |
| `unrotated_surface_deformation.ipynb` | `qec_code/surface_code/unrotated/operation.py` | Configurable unrotated-patch shrink or enlargement, updated patch metadata, and an executed full-circuit operation-and-detector diagram |
| `state_injection.ipynb` | `protocols/state_injection.py` | Non-FT magic-state injection (rotated SC) |
| `two_patch_LS.ipynb` | `protocols/two_patch_ls.py` | Two-patch ZZ lattice surgery coupler |
| `multi_patch_LS.ipynb` | *(in-progress)* | Multi-patch lattice surgery; unrotated SC N-patch coupler |
| `rotated_surface_ppm.ipynb` | `qec_code/surface_code/rotated/ppm/` + `protocols/rotated_surface_ppm.py` | Two-step explicit-route PPM sequence, built via the lowering API and the sequential experiment driver; full-circuit detector slices |

### Memory/

Memory notebooks build through `MemoryExperiment` and the `lightstim` QECPatch API.
They show a small memory circuit and, optionally, a quick decoding example.

| Notebook | Code family |
|---|---|
| `memory_surface_family.ipynb` | Rotated SC, unrotated SC, toric code |
| `memory_defective_surface_code.ipynb` | Rotated SC with a mid-circuit data-qubit defect and alternating gauge checks |
| `memory_xzzx.ipynb` | Rotated XZZX surface code |
| `memory_HGP.ipynb` | HGP codes ([[13,1,3]], [[18,2,3]], [[225,9,4]]) |
| `memory_BB.ipynb` | Bivariate Bicycle codes ([[72,12,6]] … [[288,12,18]]) |
| `memory_color.ipynb` | Triangular color code (6-6-6) |
| `memory_bacon_shor.ipynb` | Weight-2 Bacon–Shor: dedicated four-layer SE, automatic detectors, CPU MWPM results |
| `memory_subsystem_surface.ipynb` | Planar subsystem surface code: dedicated X/Z gauge extraction, circuit diagram and a small CPU-MWPM example |
| `memory_shyps.ipynb` | SHYPS: fixed-offset X/Z gauge extraction, memory circuit diagram and a noiseless correctness check |
| `memory_PQRM.ipynb` | PQRM codes (1,2,4), (1,3,5), (1,4,6) |
| `memory_repetition.ipynb` | Repetition code (sanity check) |
| `memory_4D_hadamard.ipynb` | 4D geometric code (Hadamard-encoded) |
| `memory_H_code.ipynb` | `[[n,n-4,2]]` H family: SE configuration, X/Z memory, detector slices, and a single-fault check; set `N=6` for H6 |

Generated experiment assets stay in local, ignored playground directories,
outside this directory.

### System/

| Notebook | Description |
|---|---|
| `qec_system_intro.ipynb` | QECSystem multi-patch API: define-by-run pattern, global index space |
| `define_by_run.ipynb` | Deep-dive into dynamic patch addition and coupler registration |

## Development workflow

See [`skills/notebook-workflow/SKILL.md`](../skills/notebook-workflow/SKILL.md) for the
full protocol development lifecycle: prototype → package → benchmark → demo.
