"""CPU decoding on the LDPC 3 API, including actual Sinter entry points."""

import pickle

import numpy as np
import pytest
import sinter
import stim

from lightstim.simulation.decoder_backend import (
    DecoderConfig,
    DecoderContext,
    SimulationPipeline,
    as_sinter_decoder,
    compile_decoder,
    get_decoder,
    list_decoders,
)

ldpc = pytest.importorskip("ldpc", minversion="3")
NAMES = ["ldpc-bp", "bposd", "bplsd", "vibe"]


def _model():
    return DecoderContext(dem=stim.DetectorErrorModel(
        "error(0.1) D0 L0\nerror(0.2) D0 D1\nlogical_observable L2"
    ))


def _memory(rounds=3):
    return stim.Circuit.generated(
        "surface_code:rotated_memory_z", distance=3, rounds=rounds,
        after_clifford_depolarization=0.025,
    )


@pytest.mark.parametrize("name", NAMES)
def test_batch_and_sinter_preserve_gaps_flags_and_row_order(name):
    assert name in list_decoders()
    config = DecoderConfig.from_spec({"name": name, "backend": "cpu"})
    decoder = pickle.loads(pickle.dumps(get_decoder(config.name)))
    assert isinstance(decoder, sinter.Decoder)
    ctx = DecoderContext(dem=stim.DetectorErrorModel("error(0.1) D0 D1 L9\ndetector D10"))
    shots = np.zeros((4, 11), dtype=np.uint8)
    shots[:, :2] = [[1, 1], [1, 0], [0, 1], [0, 0]]
    native = compile_decoder(decoder, ctx)
    result = native.decode_batch(shots)
    np.testing.assert_array_equal(result.converged, [True, False, False, True])
    assert result.iterations.shape == (4,)
    assert result.predictions.shape == (4, 10)
    assert not result.predictions[:, :9].any()
    assert result.predictions[[0, 3], 9].tolist() == [1, 0]
    assert native.decode_batch(shots[:0]).predictions.shape == (0, 10)

    compiled = decoder.compile_decoder_for_dem(dem=ctx.dem)
    packed = np.packbits(shots, axis=1, bitorder="little")
    actual = compiled.decode_shots_bit_packed(bit_packed_detection_event_data=packed)
    np.testing.assert_array_equal(actual, np.packbits(result.predictions, axis=1, bitorder="little"))
    np.testing.assert_array_equal(compiled.last_flags, result.converged)
    compiled.decode_shots_bit_packed(bit_packed_detection_event_data=packed[:1])
    assert compiled.last_flags is None


@pytest.mark.parametrize("name", NAMES)
def test_sinter_graphlike_task_keeps_correlated_faults(name):
    circuit = _memory()
    graph = circuit.detector_error_model(decompose_errors=True)
    assert "^" in str(graph)
    decoder = get_decoder(name)
    rows = circuit.compile_detector_sampler(seed=888).sample(500).astype(np.uint8)
    expected = compile_decoder(decoder, DecoderContext(circuit)).decode_batch(rows)
    exported = as_sinter_decoder(decoder, circuit=circuit)
    compiled = exported.compile_decoder_for_dem(dem=graph)
    actual = compiled.decode_shots_bit_packed(
        bit_packed_detection_event_data=np.packbits(rows, axis=1, bitorder="little"),
    )
    np.testing.assert_array_equal(actual, np.packbits(expected.predictions, axis=1, bitorder="little"))
    flags = np.ones(len(rows), bool) if compiled.last_flags is None else compiled.last_flags
    np.testing.assert_array_equal(flags, expected.converged)


def test_vibe_uses_original_circuit_and_respects_supplied_dem():
    circuit = _memory()
    rows = circuit.compile_detector_sampler(seed=62).sample(64).astype(np.uint8)
    expected, meta = ldpc.Vibe(circuit, backend="cpu").batch_decode(
        rows, details=True, num_threads=1,
    )
    decoder = get_decoder("vibe")
    ctx = DecoderContext(circuit)
    result = compile_decoder(decoder, ctx).decode_batch(rows)
    np.testing.assert_array_equal(result.predictions, expected)
    np.testing.assert_array_equal(result.converged, meta.converged)
    assert "matrices" not in vars(ctx)

    # The task has the same dimensions and a different logical noise model.
    dem = stim.DetectorErrorModel("error(0.1) D0\ndetector D23\nlogical_observable L0")
    rows = np.zeros((2, circuit.num_detectors), dtype=np.uint8)
    rows[1, 0] = 1
    model = compile_decoder(decoder, DecoderContext(circuit, dem=dem))
    assert not model.decode_batch(rows).predictions.any()


@pytest.mark.parametrize("name", NAMES)
def test_zero_width_models_and_noiseless_syndromes(name):
    decoder = get_decoder(name)
    ctx = DecoderContext(dem=stim.DetectorErrorModel("detector D0\nlogical_observable L1"))
    out = compile_decoder(decoder, ctx).decode_batch([[0], [1]])
    assert out.predictions.shape == (2, 2) and not out.predictions.any()
    assert out.converged.tolist() == [True, False]
    ctx = DecoderContext(dem=stim.DetectorErrorModel("error(1) L1"))
    out = compile_decoder(decoder, ctx).decode_batch(np.zeros((2, 0), dtype=np.uint8))
    assert out.predictions.tolist() == [[0, 1], [0, 1]]
    ctx = DecoderContext(dem=stim.DetectorErrorModel("error(0.2) D0 D1"))
    out = compile_decoder(decoder, ctx).decode_batch([[0, 0], [1, 1]])
    assert out.predictions.shape == (2, 0)
    assert out.converged.all()


def test_v2_aliases_and_explicit_v3_options():
    from lightstim.simulation.decoder_backend.decoders.bposd import BpOsdCpuDecoder
    from lightstim.simulation.decoder_backend.decoders.ldpc_bp import LdpcBpDecoder

    assert isinstance(get_decoder("ldpc_bp"), LdpcBpDecoder)
    assert type(get_decoder("bp_lsd")) is type(get_decoder("bplsd"))
    with pytest.warns(UserWarning, match="0.875"):
        old = get_decoder(
            "bp_osd", max_bp_iters=12, bp_method="minimum_sum", ms_scaling_factor=0,
            osd_method="osd0", schedule="parallel", use_osd=True, omp_thread_count=1,
        )
    assert isinstance(old, BpOsdCpuDecoder)
    new = get_decoder(
        "bposd", max_iterations=12, check_update="MinSum", min_sum_normalization=0.875,
        osd_method="OSD_0", schedule="SingleScanFlooding", num_threads=1,
    )
    assert old.options == new.options
    assert old.options["precision"] == "f64"
    assert get_decoder("bp", precision="f32").options["precision"] == "f32"
    assert old.num_threads == new.num_threads == 1
    assert compile_decoder(old, _model()).decode_batch([[1, 0]]).predictions.tolist() == [[1, 0, 0]]
    product = get_decoder("bp", bp_method="product_sum", schedule="serial")
    assert product.options["check_update"] == "ProductSum"
    assert product.options["precision"] == "f64"
    assert compile_decoder(product, _model()).decode_batch([[1, 1]]).converged.all()


@pytest.mark.parametrize("options", [
    {"max_iter": 5, "max_iterations": 1},
    {"bp_method": "min_sum", "check_update": "ProductSum"},
    {"ms_scaling_factor": 0.3, "min_sum_normalization": 0.6},
    {"channel_probs": [0.1]}, {"num_threads": 0},
])
def test_conflicting_or_unsafe_config_is_rejected_in_parent(options):
    with pytest.raises(ValueError):
        get_decoder("ldpc-bp", **options)


def test_legacy_zero_iterations_and_repair_flags_in_chain():
    ctx = _model()
    rows = np.array([[0, 0], [1, 0], [1, 1]], np.uint8)
    legacy = compile_decoder(get_decoder("bp", max_iter=0), ctx).decode_batch(rows)
    assert legacy.converged.all() and legacy.iterations.max() <= ctx.matrices[0].shape[1]
    skipped = compile_decoder(get_decoder("bp", max_iterations=0), ctx).decode_batch(rows)
    assert skipped.converged.tolist() == [True, False, False]
    assert not skipped.iterations.any()
    chain = get_decoder("chain", stages=[
        {"name": "ldpc-bp", "params": {"max_iterations": 0}}, "bplsd",
    ])
    repaired = compile_decoder(chain, ctx).decode_batch(rows)
    assert repaired.stage_attempts == (3, 2) and repaired.converged.all()
    np.testing.assert_array_equal(repaired.predictions, legacy.predictions)


def test_real_sinter_collect_and_worker_compile():
    circuit = stim.Circuit("X_ERROR(0.2) 0\nM 0\nDETECTOR rec[-1]\nOBSERVABLE_INCLUDE(0) rec[-1]")
    stats, = sinter.collect(
        num_workers=1, max_shots=32,
        tasks=[sinter.Task(circuit=circuit, decoder="custom-bposd")],
        custom_decoders={"custom-bposd": get_decoder("bposd")},
    )
    assert stats.shots == 32 and stats.errors == 0
    pipeline = SimulationPipeline(
        decoder_config=DecoderConfig("bplsd"), max_shots=32, max_errors=32,
        num_workers=2, batch_size=8, print_progress=False,
    )
    stats = pipeline.run(circuit)
    assert stats.shots == 32 and stats.errors == 0


def test_upstream_ldpc_sinter_decoder_remains_usable():
    from ldpc.sinter_decoder import SinterDecoder

    upstream = SinterDecoder(ldpc.BpLsdDecoder, max_iterations=10)
    ctx = _model()
    rows = np.array([[0, 0], [1, 0], [1, 1]], np.uint8)
    result = compile_decoder(upstream, ctx).decode_batch(rows)
    assert result.predictions.tolist() == [[0, 0, 0], [1, 0, 0], [0, 0, 0]]
    assert result.converged is None


@pytest.mark.parametrize("name", NAMES)
def test_file_based_sinter_compatibility(name, tmp_path):
    dem = tmp_path / "model.dem"
    dets = tmp_path / "shots.b8"
    obs = tmp_path / "predictions.b8"
    dem.write_text("error(0.1) D0 D1 L8\ndetector D10")
    dets.write_bytes(bytes([0, 0, 3, 0]))
    get_decoder(name).decode_via_files(
        num_shots=2, num_dets=11, num_obs=9, dem_path=dem,
        dets_b8_in_path=dets, obs_predictions_b8_out_path=obs, tmp_dir=tmp_path,
    )
    assert obs.read_bytes() == bytes([0, 0, 0, 1])


@pytest.mark.parametrize("name", NAMES)
def test_windowed_circuit_and_sinter_task_agree(name):
    circuit = _memory(rounds=6)
    rows = circuit.compile_detector_sampler(seed=888).sample(80).astype(np.uint8)
    decoder = get_decoder(name, window=3, commit=1)
    expected = compile_decoder(decoder, DecoderContext(circuit)).decode_batch(rows)
    task = as_sinter_decoder(decoder, circuit=circuit).compile_decoder_for_dem(
        dem=circuit.detector_error_model(decompose_errors=True),
    )
    packed = task.decode_shots_bit_packed(
        bit_packed_detection_event_data=np.packbits(rows, axis=1, bitorder="little"),
    )
    np.testing.assert_array_equal(packed, np.packbits(expected.predictions, axis=1, bitorder="little"))
    flags = np.ones(len(rows), bool) if task.last_flags is None else task.last_flags
    np.testing.assert_array_equal(flags, expected.converged)
    assert "detector_rounds" not in decoder.options
