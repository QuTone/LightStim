"""Check the compact drawing and the circuit diagram shown in the BB PPM example."""

import ast
import json
import re
from pathlib import Path
from types import SimpleNamespace

import pytest
import stim

from lightstim.protocols.bb_ppm import BBPPMExperiment
from lightstim.qec_code.BB_code.ppm import build_tour_de_gross_code
from lightstim.qec_code.BB_code.ppm.reporting import compact_circuit_layout
from tests.test_bb_ppm_reference import _case

NOTEBOOK = Path(__file__).resolve().parents[1] / 'notebooks/LogicalOps/logical_PPM_BB_code.ipynb'


def test_circuit_layout_moves_lpu_and_its_detector_together():
    circuit = stim.Circuit("""
        QUBIT_COORDS(0, 0) 0
        QUBIT_COORDS(3, 1) 1
        QUBIT_COORDS(100, 100) 2
        QUBIT_COORDS(101, 100) 3
        REPEAT 2 {
            CX 0 2
            M 2
            SHIFT_COORDS(0, 0, 1)
            DETECTOR(100, 100, 0) rec[-1]
            TICK
        }
        OBSERVABLE_INCLUDE(0) rec[-1]
    """)
    original = circuit.copy()
    drawing = compact_circuit_layout(circuit, bb_qubits=2)
    assert circuit == original
    assert drawing.get_final_qubit_coordinates() == {
        0: [0, 0], 1: [3, 1], 2: [1, 3], 3: [2, 3],
    }
    assert drawing.get_detector_coordinates() == {0: [1, 3, 1], 1: [1, 3, 2]}
    for before, after in zip(original.flattened(), drawing, strict=True):
        if before.name in ('DETECTOR', 'QUBIT_COORDS'):
            assert (before.name, before.targets_copy()) == (after.name, after.targets_copy())
        else:
            assert before == after
    assert compact_circuit_layout(circuit, bb_qubits=4) == original


def test_y1_lpu_attach_ticks_reset_the_lpu_and_prepare_the_bell_pair():
    """Ticks 12 to 14 of Y1, which the notebook draws: edge reset; the reset of the check qubits that act
    in the first gate layer, 377 in Z; that layer with the Bell CNOT. A check qubit is reset in the tick
    before its first gate. The LPU qubits, numbered after the BB patch, have no operation before."""
    experiment, circuit, _ = _case('y1', BBPPMExperiment)
    native = experiment._natives['Y', 'I']
    first_layer = {a for _, a, _ in native.gate_layers[0]} | {q for pair in native.bell_pairs for q in pair}
    bb_qubits = build_tour_de_gross_code().num_qubits
    moments = [[]]
    for instruction in circuit.flattened():
        if instruction.name == 'TICK':
            moments.append([])
        elif instruction.name not in ('QUBIT_COORDS', 'DETECTOR', 'OBSERVABLE_INCLUDE', 'SHIFT_COORDS'):
            moments[-1] += [(instruction.name, [target.value for target in instruction.targets_copy()])]
    assert not [q for moment in moments[:12] for _, qubits in moment for q in qubits if q >= bb_qubits]
    edge_reset, check_reset, gates = moments[12:15]
    [(name, edge)] = edge_reset
    assert name == 'R' and len(edge) == 47 and min(edge) >= bb_qubits
    assert sorted((name, len(qubits)) for name, qubits in check_reset) == [('R', 1), ('RX', 23)]
    assert ('R', [377]) in check_reset
    assert {q for _, qubits in check_reset for q in qubits} == first_layer
    assert not set(edge) & {q for _, qubits in check_reset for q in qubits}
    pairs = {tuple(qubits[k:k + 2]) for name, qubits in gates if name == 'CX'
             for k in range(0, len(qubits), 2)}
    assert (342, 377) in pairs


@pytest.fixture(scope='module')
def notebook():
    return json.loads(NOTEBOOK.read_text(encoding='utf-8'))


@pytest.fixture(scope='module')
def circuit_diagram_cell(notebook):
    """The diagram cell and the heading above it."""
    [index] = [i for i, cell in enumerate(notebook['cells'])
               if cell['cell_type'] == 'code' and 'detslice-with-ops-svg' in ''.join(cell['source'])]
    return notebook['cells'][index - 1], notebook['cells'][index]


def _ticks(svg):
    return sorted(int(tick) for tick in re.findall(r'id="tick_border:[^"]*:(\d+)"', svg))


def _content(svg):
    """What a diagram shows, without its styling: its element ids and its text."""
    return (sorted(re.findall(r'id="([^"]+)"', svg)),
            sorted(text.strip() for text in re.findall(r'>([^<>]+)<', svg) if text.strip()))


def test_notebook_shows_ticks_12_to_14_inline_and_no_png_of_the_circuit(notebook, circuit_diagram_cell):
    heading, cell = circuit_diagram_cell
    assert ''.join(heading['source']) == '## 2. Circuit Diagram, Ticks 12–14'
    # The cell shows the value of its last statement; the full diagram is a commented-out line after it.
    source = ''.join(cell['source'])
    assert ast.unparse(ast.parse(source).body[-1]) == "drawing.diagram('detslice-with-ops-svg', tick=range(12, 15))"
    assert source.splitlines()[-1].startswith('# drawing.diagram("detslice-with-ops-svg")  # uncomment')
    [svg] = [''.join(out['data']['image/svg+xml']) for out in cell['outputs'] if 'image/svg+xml' in out.get('data', {})]
    assert _ticks(svg) == [12, 13, 14]
    assert svg.count('id="qubit_dot:') == 3 * 378
    assert len(svg.encode()) < 800_000
    # The only raster image is the figure of the logical error rates.
    [png_cell] = [cell for cell in notebook['cells'] if any('image/png' in out.get('data', {}) for out in cell.get('outputs', []))]
    assert 'plt.show()' in ''.join(png_cell['source'])
    assert NOTEBOOK.stat().st_size < 2_000_000


def test_saved_diagram_shows_the_circuit_built_now(circuit_diagram_cell):
    _, cell = circuit_diagram_cell
    [svg] = [''.join(out['data']['image/svg+xml']) for out in cell['outputs'] if 'image/svg+xml' in out.get('data', {})]
    _, circuit, _ = _case('y1', BBPPMExperiment)
    bb_qubits = build_tour_de_gross_code().num_qubits
    drawing = compact_circuit_layout(circuit, bb_qubits=bb_qubits)
    fresh = str(drawing.diagram('detslice-with-ops-svg', tick=range(12, 15)))
    assert _content(svg) == _content(fresh)


def test_full_diagram_is_drawn_only_when_its_line_is_uncommented(circuit_diagram_cell):
    """Run the cell on a small circuit whose LPU qubits 2 and 3 attach in ticks 12 to 14."""
    _, cell = circuit_diagram_cell
    circuit = stim.Circuit("""
        QUBIT_COORDS(0, 0) 0
        QUBIT_COORDS(1, 0) 1
        QUBIT_COORDS(0, 1) 2
        QUBIT_COORDS(1, 1) 3
    """ + "H 0\nTICK\n" * 12 + """
        R 2
        TICK
        R 3
        TICK
        CX 2 3
        TICK
        M 0 1 2 3
    """)
    source = ''.join(cell['source'])

    def shown(source):
        """What Jupyter shows for the cell: the value of its last statement."""
        *body, last = ast.parse(source).body
        namespace = {'circuit': circuit, 'gross': SimpleNamespace(num_qubits=2),
                     'compact_circuit_layout': compact_circuit_layout}
        exec(compile(ast.Module(body=body, type_ignores=[]), 'cell', 'exec'), namespace)
        return str(eval(compile(ast.Expression(body=last.value), 'cell', 'eval'), namespace))

    assert _ticks(shown(source)) == [12, 13, 14]
    # Uncommented, the full diagram is the last statement and Jupyter shows it: every tick, every qubit.
    [full] = [line for line in source.splitlines() if line.startswith('# drawing.diagram(')]
    drawn = shown(source.replace(full, full.removeprefix('# ')))
    assert _ticks(drawn) == list(range(circuit.num_ticks + 1))
    assert drawn.count('id="qubit_dot:') == (circuit.num_ticks + 1) * circuit.num_qubits
