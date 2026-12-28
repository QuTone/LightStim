# Contributing to LightStim

Thanks for your interest in contributing! LightStim is a QEC research framework
under active development. The notes below are specific to this repo — read them
before opening a PR so you don't get caught by the gotchas we hit during
development.

If you're using an AI coding assistant (Claude Code, Codex, Cursor), point it
at `skills/SKILL.md` first — that catalog routes the assistant to the right
abstractions for each kind of contribution.

## 1. Development setup

To use a released version, start with [Getting Started](docs/getting_started.md).
For development, clone the pinned Stim submodule with the repository.
The commands below use CPython 3.11 to match the main test job.

```bash
git clone --recurse-submodules https://github.com/QuTone/LightStim.git
cd LightStim
python3.11 -m venv venv
source venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install -e . pytest pytest-timeout seaborn "httpx==0.28.1"
python -m pip check
```

In an existing clone, run `git submodule update --init third_party/stim`
before the editable install. Use a C++20 compiler to exercise the
[native Tracker](docs/api/native_tracker.md). The reference implementation
works without the optional extensions. For Clifft tests, use Python 3.12
and `python -m pip install -e ".[clifft]"` or configure a
[separate worker](docs/api/simulation.md#clifftsampler).

For notebook contributions, register the active environment and select
the **LightStim** kernel in Jupyter.

```bash
python -m pip install -e ".[dev]"
python -m ipykernel install --user --name=lightstim --display-name="LightStim"
```

## 2. Running tests

Run the main test selection, a targeted smoke check or the full suite
from the checkout root.

```bash
python -m pytest tests/ -m "not slow" --timeout=90 -q
python -m pytest tests/ -m smoke -q
python -m pytest tests/ -q
```

[CI](.github/workflows/ci.yml) runs on pull requests and pushes to main.
For changes to acceptance or scoring, check the
[evaluation examples](docs/api/evaluation.md) with an installed build.
Maintainers can follow the [release guide](docs/releasing.md) for artifact checks.

## 3. Adding a new QEC code

1. Subclass `lightstim.ir.qec_patch.QECPatch` in
   `lightstim/qec_code/<your_code>/code_patch.py` — define qubit coordinates,
   stabilizers, and logical operators.
2. Implement an SE block (`SE_block.py`) that defines syndrome extraction
   circuits for your code's stabilizers.
3. Read `skills/extend-new-code/SKILL.md` for the conventions
   (coordinate system, stabilizer encoding, what the auto-detector pipeline
   needs from you).
4. Add a noiseless-build test for memory experiments using your code in
   `tests/test_protocols.py` (the `TestMemory` class).

For deterministic memory experiments, check noiseless detector and
observable flips, the expected logical sign, and the independent count of
detector and observable parities. Compare with a physical or logical
prediction for the patch.

## 4. Adding a new protocol / HTTP endpoint

Protocols live in `lightstim/protocols/` and orchestrate `QECPatch` +
`QECSystem` + `CircuitBuilder` into a buildable experiment (e.g.
`MemoryExperiment`, `BellTeleportTG`).

**If you expose your protocol over HTTP** (so it shows up in the web UI):

1. Add a Pydantic request model + endpoint to `server/main.py`.
2. **Add a smoke test in `tests/test_api.py`** — the test class
   `TestEndpoints` has a pattern to copy. CI gates new endpoints on this.
3. **Cross-repo coordination** — the front-end repo
   ([LightStim-front-end](https://github.com/QuTone/LightStim-front-end))
   has an `ENDPOINT_MAP` in `src/lib/api.ts` and protocol catalog in
   `src/data/experiments.ts`. Add your endpoint there too, or the UI
   won't see it.

If you change the **JSON output shape** (e.g. add a new field to
`export_all()` in `lightstim/visualize/export.py`):
- Update `tests/test_export.py::test_export_top_level_keys` to match
- Update `CircuitPayload` interface in
  `LightStim-front-end/src/lib/api.ts`
- Mention it in your PR description — the front-end repo needs a
  coordinated PR

## 5. Adding a new decoder

Decoders register by name and backend under `lightstim/simulation/decoder_backend/`.

1. Implement `compile(context)` and return a batch solver that produces
   `DecodeResult`. For a matrix-based plugin, subclass `ExternalDecoder`.
   Existing Sinter plugins can still provide `compile_decoder_for_dem`.
2. Call `register_decoder("<name>", YourDecoder, aliases=[...],
   backend="cpu"|"gpu"|"fpga")` at module bottom so it's discoverable
   via `DecoderConfig(name="<name>", backend="...")`.
   An optional `sector_solver=` factory enables [complementary gap
   scoring](docs/api/simulation.md#registering-a-sector-solver). Test both
   cost columns against an independent small model.
3. Add a soft-import hook in
   `lightstim/simulation/decoder_backend/decoders/__init__.py` behind a
   `importlib.util.find_spec` guard so missing optional dependencies
   don't break startup.
4. Add a smoke test in `tests/test_simulation_backend_quality.py` —
   verify `list_decoders()` includes your name and the pipeline produces
   nonzero LER on the trivial single-qubit observable circuit.

The full walkthrough — including three concrete patterns (thin wrapper,
parameter translation, custom DEM-matrix decode) drawn from the existing
PyMatching / BPOSD / MWPF / cudaqx implementations — lives in
[`skills/extend-new-decoder/SKILL.md`](skills/extend-new-decoder/SKILL.md).
Read `skills/simulate-decode/SKILL.md` for how decoders are *used* by
`SimulationPipeline`, and `lightstim/simulation/README.md` for the
backend architecture.

## 6. Adding a new noise model

Noise is applied as a post-processing pass on a clean circuit
(`lightstim/noise/injector.py`), driven by composable `NoiseRule`s.

1. Define new rules in `lightstim/noise/rules.py` if you need new
   error channels (e.g. amplitude damping, leakage). Each rule maps gate
   names to stim noise instructions.
2. Register the model in `NoiseInjector` so it can be selected by name.
3. Add any new noise parameters to `lightstim/noise/config.py`
   (`NoiseConfig`).
4. Add a smoke test in `tests/test_pipeline.py` — at minimum verify
   `stats.errors > 0` at `p=0.05` (proves the noise actually injects).

Read `skills/custom-noise/SKILL.md` for the design rationale (rule
composition, why post-processing instead of inline).

## 7. Notebook policy

Notebooks in `notebooks/` are tracked **with outputs** for reproducibility
— a reader should be able to see the result without running anything. But:

- **Trim oversized SVG outputs** (single cell > 10 MB) — stim circuit
  diagrams can balloon; comment out the `.diagram(...)` call and leave a
  note (e.g. `# uncomment to render, large SVG`) instead of shipping it
- Select the `LightStim` kernel with the dependencies used by your notebook.
- **Don't commit `.ipynb_checkpoints/`** (already gitignored)
- For a new feature, add or update a notebook in the matching subdir
  (`Memory/`, `LogicalOps/`, `LogicalCircuits/`, `System/`, `CrossLS/`)

If you add a new notebook, make sure `git ls-files notebooks/ | xargs du -ck`
total stays under ~60 MB. Bigger artifacts should go to the Zenodo archive
referenced in `benchmarks/*/README.md`.

## 8. CI requirements

Every PR must:

1. Pass `pytest tests/ -m "not slow" --timeout=90` (the CI command).
2. Include tests for new code paths:
   - New QEC code → `tests/test_protocols.py`
   - New HTTP endpoint → `tests/test_api.py`
   - New decoder → `tests/test_simulation_backend_quality.py` or `test_pipeline.py`
   - New noise model → `tests/test_pipeline.py`
3. Not regress existing tests.

You can simulate CI locally with:
```bash
venv/bin/python -m pytest tests/ -m "not slow" --timeout=90 -q
```

## 9. Commit message style

We use Conventional Commits. Common prefixes:

| Prefix | When |
|---|---|
| `feat(<area>):` | New functionality |
| `fix(<area>):` | Bug fix |
| `refactor(<area>):` | Restructuring without behavior change |
| `test:` / `test(<area>):` | Adding or fixing tests |
| `docs:` / `docs(<area>):` | Documentation only |
| `chore(<area>):` | Maintenance, deps, formatting |

`<area>` is one of: `api`, `ir`, `noise`, `protocols`, `simulation`,
`qec_code`, `tests`, `notebooks`, `frontend`. Examples:

```
feat(api): add /api/circuit/multi-patch-ls endpoint with init_basis override
fix(tracker): handle paused stabilizer reclassification for N>2 coupler
refactor(simulation): split decoder backend into per-decoder modules
test(protocols): cover noiseless memory builds
```

## 10. PR scope and paper artifacts

**Don't modify** these directories without coordinating — they are
paper-reproducibility artifacts:

- `paper_artifact/*/precompute/` — canonical reference data committed
  by the authors. Reviewers compare their local re-runs against these.
  Changing them invalidates the paper's reproducibility claim.
- `LICENSE`, `CITATION.cff` (if present)

**These are gitignored, don't worry about them in PRs**:

- `paper_artifact/*/results/` (local re-runs)
- `benchmarks/*/results/` (archived on Zenodo separately)
- `archive/`, `processing/`, `eval/` (development scratchpads)

**Keep PRs scoped.** One feature / one fix per PR. If you're tempted to
"clean up while I'm here," split that into a separate `chore: ...` PR.
Mixed PRs are harder to review and harder to revert if needed.

### Documentation placement

- Put setup instructions in `docs/getting_started.md`, shared API contracts in
  `docs/api/`, and project direction in `docs/vision.md`.
- Document component-specific usage and limits in the relevant module's
  `README.md` or docstrings. Put runnable walkthroughs alongside the example
  or notebook they explain.
- Keep dated implementation plans, review/session notes, assistant workflow
  output, and exploratory results in the local, gitignored `archive/`.
  `docs/design/`, `docs/specs/`, and `docs/superpowers/` are also ignored;
  do not use them for public documentation.
- When a development note contains a lasting API contract, verify it against
  the implementation and summarize it in the appropriate public reference.
  Keep implementation history in Git and local notes.

## License

By contributing, you agree that your contributions will be licensed under
the Apache License 2.0, the same as the rest of LightStim.

## Questions?

Open an issue with the `question` label. For larger design discussions
(new code family, new protocol, architecture change), open an issue first
to align on direction before writing the PR.

For private inquiries (collaboration, security disclosures, anything not
suited for a public issue), email Xiang Fang at <x8fang@ucsd.edu>.
