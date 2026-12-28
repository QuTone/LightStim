"""Native decoding, Sinter interoperability and per-stage failure semantics."""

import numpy as np
import pytest
import stim

from lightstim.simulation.decoder_backend import (
    DecoderConfig,
    DecoderContext,
    DecodeResult,
    SimulationPipeline,
    SinterDecoderAdapter,
    as_sinter_decoder,
    compile_decoder,
    get_decoder,
    registry,
)
from lightstim.simulation.decoder_backend.external import ExternalDecoder


def _memory():
    return stim.Circuit.generated(
        "surface_code:rotated_memory_z", distance=3, rounds=3, after_clifford_depolarization=0.01,
    )


class Echo:
    """Pure native plugin. Never sees logical sample values."""

    def compile(self, context):
        assert context.num_detectors == context.num_observables
        return self

    def decode_batch(self, syndromes):
        return DecodeResult(syndromes, syndromes[:, 0] == 0)


class Legacy:
    def compile_decoder_for_dem(self, *, dem):
        return self

    def decode_shots_bit_packed(self, *, bit_packed_detection_event_data):
        return bit_packed_detection_event_data.copy()


class MatrixEcho(ExternalDecoder):
    output_type = "correction"

    def setup(self, *, H, **_):
        self.width = H.shape[1]

    def decode_single(self, syndrome):
        return syndrome[:self.width], True


def test_context_keeps_original_circuit_and_caches_each_model():
    circuit = _memory()
    ctx = DecoderContext(circuit)
    assert ctx.circuit is circuit
    assert ctx.dem is ctx.dem and ctx.graphlike is ctx.graphlike
    assert ctx.matrices is ctx.matrices
    assert ctx.matrices[0].format == "csr"
    assert ctx.dem == circuit.detector_error_model()
    assert ctx.graphlike.dem == circuit.detector_error_model(decompose_errors=True)
    assert ctx.graphlike.dem != ctx.dem
    override = DecoderContext(circuit, dem=ctx.dem)
    assert override.graphlike.dem is ctx.dem
    with pytest.raises(ValueError, match="matching"):
        DecoderContext(circuit, dem=stim.DetectorErrorModel("error(0.1) L0"))
    with pytest.raises(ValueError, match="circuit or"):
        DecoderContext()


def test_compile_isolation_empty_rows_and_duplicate_columns():
    decoder = MatrixEcho()
    ctx = DecoderContext(dem=stim.DetectorErrorModel("error(0.1) D0 L2\nerror(0.2) D0 L2"))
    model = compile_decoder(decoder, ctx)
    other = compile_decoder(decoder, DecoderContext(dem=stim.DetectorErrorModel(
        "error(0.1) D0 L0\nerror(0.2) D1 L1"
    )))
    assert other.decode_batch([[0, 1]]).predictions.tolist() == [[0, 1]]
    result = model.decode_batch([[1], [0]])
    assert result.predictions.tolist() == [[0, 0, 1], [0, 0, 0]]
    assert result.corrections.tolist() == [[1], [0]]
    assert result.converged.tolist() == [True, True]
    empty = model.decode_batch(np.empty((0, 1), np.uint8))
    assert empty.predictions.shape == (0, 3) and empty.corrections.shape == (0, 1)


def test_sinter_round_trip_little_endian_padding_and_failure_metadata():
    sinter = pytest.importorskip("sinter")
    dem = stim.DetectorErrorModel("detector D10\nlogical_observable L10")
    decoder = as_sinter_decoder(Echo())
    assert isinstance(decoder, sinter.Decoder)
    compiled = decoder.compile_decoder_for_dem(dem=dem)
    packed = np.array([[1, 255], [128, 5]], dtype=np.uint8)
    out = compiled.decode_shots_bit_packed(bit_packed_detection_event_data=packed)
    assert out.tolist() == [[1, 7], [128, 5]]
    assert compiled.last_flags.tolist() == [False, True]
    compiled.decode_shots_bit_packed(bit_packed_detection_event_data=packed[1:])
    assert compiled.last_flags is None
    rows = np.unpackbits(packed, axis=1, bitorder="little")[:, :11]
    result = compile_decoder(SinterDecoderAdapter(decoder), DecoderContext(dem=dem)).decode_batch(rows)
    np.testing.assert_array_equal(result.predictions, rows)
    assert result.converged.tolist() == [False, True]


def test_sinter_collect_accepts_exported_native_decoder():
    sinter = pytest.importorskip("sinter")
    c = stim.Circuit("X_ERROR(0.2) 0\nM 0\nDETECTOR rec[-1]\nOBSERVABLE_INCLUDE(0) rec[-1]")
    stats, = sinter.collect(
        num_workers=1, max_shots=64, tasks=[sinter.Task(circuit=c, decoder="echo")],
        custom_decoders={"echo": as_sinter_decoder(Echo())},
    )
    # Standalone Sinter uses predictions only. LightStim failure policy is
    # tested separately in the pipeline.
    assert stats.shots >= 64 and stats.errors == 0


@pytest.mark.parametrize("workers", [1, 2])
def test_native_registry_and_chain_preserve_batch_state(monkeypatch, workers):
    monkeypatch.setitem(registry._decoder_registry, "echo-native", {"cpu": Echo})
    monkeypatch.setitem(registry._decoder_registry, "echo-legacy", {"cpu": Legacy})
    c = stim.Circuit("X_ERROR(0.2) 0\nM 0\nDETECTOR rec[-1]\nOBSERVABLE_INCLUDE(0) rec[-1]")
    config = DecoderConfig.chain(["echo-native", "echo-legacy"])
    stats = SimulationPipeline(
        config, max_shots=128, batch_size=16, num_workers=workers, print_progress=False,
    ).run(c)
    assert stats.shots == stats.post_selected_shots == 128 and stats.errors == 0
    chain = get_decoder("chain", **config.params)
    model = compile_decoder(chain, DecoderContext(c))
    batch = model.decode_batch([[1], [0], [1]])
    assert batch.stage_attempts == (3, 2)
    assert batch.predictions.ravel().tolist() == [1, 0, 1]
    assert batch.converged is None
    all_ok = model.decode_batch([[0]])
    assert all_ok.stage_attempts == (1, 0) and all_ok.converged.tolist() == [True]
    assert batch.stage_attempts == (3, 2)
    # Missing flags cannot silently prevent a fallback.
    wrong = get_decoder("chain", stages=["echo-legacy", "echo-native"])
    with pytest.raises(ValueError, match="does not report convergence"):
        compile_decoder(wrong, DecoderContext(c)).decode_batch([[0]])


def test_sinter_legacy_none_is_distinct_from_missing_convergence():
    ctx = DecoderContext(dem=stim.DetectorErrorModel("error(0.1) D0 L0"))
    plugin = Legacy()
    model = compile_decoder(plugin, ctx)
    assert model.decode_batch([[1]]).converged is None
    plugin.last_flags = None
    assert model.decode_batch([[1]]).converged.tolist() == [True]
    plugin.last_flags = np.array([False])
    failed = model.decode_batch([[1]])
    plugin.last_flags[0] = True
    assert failed.converged.tolist() == [False]


def test_pymatching_native_and_packed_results_agree():
    c = _memory()
    ctx = DecoderContext(c)
    decoder = get_decoder("mwpm")
    shots = c.compile_detector_sampler(seed=16).sample(64)
    native = compile_decoder(decoder, ctx).decode_batch(shots)
    packed = decoder.compile_decoder_for_dem(dem=ctx.graphlike.dem).decode_shots_bit_packed(
        bit_packed_detection_event_data=np.packbits(shots, axis=1, bitorder="little")
    )
    np.testing.assert_array_equal(packed, np.packbits(native.predictions, axis=1, bitorder="little"))


def test_malformed_batch_never_broadcasts_into_scoring():
    c = DecoderContext(dem=stim.DetectorErrorModel("error(0.1) D0 L0"))
    decoder = Echo()
    model = compile_decoder(decoder, c)
    for invalid in ([[2]], [[-1]], [[0, 1]], [1]):
        with pytest.raises(ValueError, match="yndromes"):
            model.decode_batch(invalid)
    decoder.decode_batch = lambda rows: DecodeResult(rows[:1])
    with pytest.raises(ValueError, match="observable predictions"):
        model.decode_batch([[0], [1]])
    decoder.decode_batch = lambda rows: DecodeResult(rows, np.ones((2, 1), bool))
    with pytest.raises(ValueError, match="convergence"):
        model.decode_batch([[0], [1]])


def test_external_single_can_reuse_buffers_without_changing_later_rows():
    class Scratch(ExternalDecoder):
        output_type = "observables"

        def setup(self, **_):
            self.buffer = np.empty(1, np.uint8)

        def decode_single(self, syndrome):
            self.buffer[:] = syndrome
            syndrome[:] = 0
            return self.buffer, True

    rows = np.array([[1], [0], [1]], dtype=np.uint8)
    context = DecoderContext(dem=stim.DetectorErrorModel("error(0.1) D0 L0"))
    result = compile_decoder(Scratch(), context).decode_batch(rows)
    assert rows.tolist() == result.predictions.tolist() == [[1], [0], [1]]


def test_correlated_model_preserves_repeat_offsets_and_cancelling_targets():
    dem = stim.DetectorErrorModel("""
        repeat 2 {
            error(0.15) D0 L1 ^ D0 D1 L1
            detector(1, 3) D1
            shift_detectors 2
        }
    """)
    ctx = DecoderContext(dem=dem)
    joint = ctx.correlated
    assert joint is ctx.correlated and ctx.dem is dem
    assert "^" in str(dem) and "^" not in str(joint.dem)
    assert joint.dem[0].repeat_count == 2
    assert joint.dem.get_detector_coordinates() == dem.get_detector_coordinates()
    assert (joint.num_detectors, joint.num_observables) == (4, 2)
    for actual, expected in zip(joint.matrices[:2], ctx.matrices[:2], strict=True):
        assert (actual != expected).nnz == 0
    np.testing.assert_array_equal(joint.matrices[2], ctx.matrices[2])


def test_joint_context_recovers_exact_priors_only_for_the_reference_dem():
    circuit = _memory()
    reference = DecoderContext(circuit)
    split = circuit.detector_error_model(decompose_errors=True)
    ctx = DecoderContext(circuit, dem=split)
    assert ctx.correlated.dem == reference.dem
    np.testing.assert_array_equal(ctx.correlated.matrices[2], reference.matrices[2])

    custom = split + stim.DetectorErrorModel("error(0.2) D0 ^ L0")
    ctx = DecoderContext(circuit, dem=custom)
    assert ctx.correlated.dem.num_errors == custom.num_errors
    assert ctx.correlated.dem != reference.dem
    assert ctx.graphlike.dem is custom


@pytest.mark.parametrize("gauge", [False, True])
def test_partial_decomposition_recovers_exact_priors_and_preserves_options(gauge):
    circuit = _memory() + stim.Circuit("""
        R 100
        X_ERROR(0.1) 100
        M 100
        DETECTOR rec[-1]
        DETECTOR rec[-1]
        DETECTOR rec[-1]
    """)
    if gauge:
        circuit += stim.Circuit("RX 101\nM 101\nDETECTOR rec[-1]")
    options = {"allow_gauge_detectors": gauge, "approximate_disjoint_errors": True}
    with pytest.raises(ValueError, match="decompose"):
        circuit.detector_error_model(decompose_errors=True, **options)
    partial = circuit.detector_error_model(
        decompose_errors=True, ignore_decomposition_failures=True, **options,
    )
    assert "^" in str(partial)
    ctx = DecoderContext(circuit, dem=partial, **options)
    joint = ctx.correlated
    assert joint.allow_gauge_detectors is gauge
    assert joint.approximate_disjoint_errors
    assert joint.dem == circuit.detector_error_model(**options)
    # Never replace a user's noise model just because its dimensions match.
    override = partial + stim.DetectorErrorModel("error(0.4) D1 ^ L0")
    custom = DecoderContext(circuit, dem=override, **options).correlated
    assert custom.dem != joint.dem and custom.dem.num_errors == override.num_errors


def test_chain_retries_original_rows_when_a_stage_uses_input_as_scratch(monkeypatch):
    class InPlace(Echo):
        def decode_batch(self, syndromes):
            converged = syndromes[:, 0] == 0
            syndromes.fill(0)
            return DecodeResult(syndromes, converged)

    monkeypatch.setitem(registry._decoder_registry, "in-place", {"cpu": InPlace})
    monkeypatch.setitem(registry._decoder_registry, "echo-legacy", {"cpu": Legacy})
    context = DecoderContext(dem=stim.DetectorErrorModel("error(0.1) D0 L0"))
    chain = get_decoder("chain", stages=["in-place", "echo-legacy"])
    rows = np.array([[1], [0], [1]], dtype=np.uint8)
    result = compile_decoder(chain, context).decode_batch(rows)
    assert result.stage_attempts == (3, 2)
    assert result.predictions.ravel().tolist() == [1, 0, 1]
    assert rows.ravel().tolist() == [1, 0, 1]


def test_chain_validates_input_once_and_checks_each_stage(monkeypatch):
    from lightstim.simulation.decoder_backend import core

    class Bad(Echo):
        def decode_batch(self, syndromes):
            return DecodeResult(np.full_like(syndromes, 2))

    monkeypatch.setitem(registry._decoder_registry, "good", {"cpu": Echo})
    monkeypatch.setitem(registry._decoder_registry, "bad", {"cpu": Bad})
    context = DecoderContext(dem=stim.DetectorErrorModel("error(0.1) D0 L0"))
    inner = {"name": "chain", "params": {"stages": ["good", "good"]}}
    model = compile_decoder(get_decoder("chain", stages=[inner, "good"]), context)
    bits = core._bits
    checked = []

    def count(data, shape, label):
        if label == "syndromes":
            checked.append(shape)
        return bits(data, shape, label)

    monkeypatch.setattr(core, "_bits", count)
    result = model.decode_batch(np.array([[False], [True], [False]]))
    assert result.stage_attempts == (3, 1)
    assert checked == [(3, 1)]
    with pytest.raises(ValueError, match="syndromes"):
        model.decode_batch([[2]])
    for stages in (["bad", "good"], ["good", "bad"]):
        with pytest.raises(ValueError, match="observable predictions"):
            compile_decoder(get_decoder("chain", stages=stages), context).decode_batch([[1]])


def test_checked_offsets_preserve_result_fields_and_validate_corrections():
    from lightstim.simulation.decoder_backend.decoders._matrix import (
        compile_matrix_decoder,
    )

    class Solver(Echo):
        def decode_batch(self, syndromes):
            return DecodeResult(
                syndromes, np.ones(len(syndromes), bool), corrections=syndromes,
                iterations=np.arange(len(syndromes)), stage_attempts=(len(syndromes),),
            )

    ctx = DecoderContext(dem=stim.DetectorErrorModel("error(0.75) D0 L0"))
    decoder = Echo()
    decoder.compile = lambda ctx: compile_matrix_decoder(ctx.matrices, lambda *args: Solver())
    result = compile_decoder(decoder, ctx).decode_batch([[1], [0]])
    assert result.predictions.tolist() == [[1], [0]]
    assert result.stage_attempts == (2,)
    assert result.corrections.tolist() == [[0], [1]]
    assert result.iterations.tolist() == [0, 1]
    invalid = Echo()
    invalid.decode_batch = lambda rows: DecodeResult(rows, corrections=[1, 0])
    with pytest.raises(ValueError, match="correction"):
        compile_decoder(invalid, ctx).decode_batch([[1], [0]])
