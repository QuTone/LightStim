# Decoder tutorials

Choose a notebook by what you want to change. Both start from a small
rotated surface-code memory experiment and include executed outputs.

| Start here | What you can try with a core install | Optional examples |
|---|---|---|
| [Combine decoders, confidence and postselection](how-to-combine-decoders.ipynb) | Compare matching and MLE gaps, replay two thresholds, check a live decision and recover with matching | Retry BP failures with BP+LSD and compare packed Sinter predictions |
| [Add a decoder to LightStim](how-to-add-new-decoders.ipynb) | Register a native stage, test fallback routing, solve two logical sectors by hand and wrap a library | Use LDPC 3 corrections, register a Sinter factory and run Relay-BP and MWPF |

## Run from a checkout

Use Python 3.11 or newer. In an activated environment at the repository root,
install this checkout so your code matches the notebooks.

```bash
python -m pip install -e . jupyterlab ipykernel
python -m ipykernel install --user --name=lightstim --display-name="LightStim"
python -m jupyterlab tutorials
```

Choose **LightStim** as the kernel. Use **Restart Kernel and Run All Cells**
after changing the environment. A fresh kernel also clears any decoders
registered by earlier runs.

| To add | Run in the same environment |
|---|---|
| Native CPU BP, BP+OSD, BP+LSD and Vibe | `python -m pip install "ldpc>=3,<4"` |
| Sinter interoperability | `python -m pip install -e ".[sinter]"` |
| Both, plus MWPF, Relay-BP and Tesseract | `python -m pip install -e ".[decoders]"` |

The notebooks use one worker and a fixed batch for local comparisons.
Exact counts can vary with the simulator version and CPU. Each notebook
checks the results against another calculation on the same inputs.

For longer runs, see the [simulation API](../docs/api/simulation.md),
[LDPC 3 migration notes](../docs/api/simulation.md#migrating-cpu-decoders-to-ldpc-3)
and [live evaluation guide](../docs/api/evaluation.md#restrict-the-inputs-to-acceptance).
