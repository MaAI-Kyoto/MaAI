"""Unit and end-to-end tests for mode='bc_type', BackchannelEncoder, and BackchannelLibrary.

Always run (random weights / synthetic waveforms, no external files needed):
  - VapGPT_bc_type: forward_batch == forward(return_all_frames=True) == trimmed KV stream
  - Semantic interpretation helpers (describe_cluster, cluster_labels, interpret)
  - ConsoleBar rendering for single bc_type and MaaiMultiple combined results
  - BackchannelEncoder (scipy prosody fallback, project_features, interpret_embedding,
    encode_batch with stub Mimi) & BackchannelLibrary (add_waveform, match, save/load)

Optional real-model & real-WAV end-to-end tests (set MAAI_BC_TYPE_LOCAL_MODEL=/path/to/*.pt):
  - Maai (PyTorch Mimi streaming) == MaaiBatch frame-by-frame on real stereo dialogue WAVs
  - Maai (ONNX Mimi streaming) when onnxruntime is installed
  - MaaiMultiple sharing a single Mimi encoder with mode='bc_type'
  - BackchannelEncoder + BackchannelLibrary on real audio with pretrained kyutai/mimi

Run: python tests/test_bc_type.py   (or pytest tests/test_bc_type.py)
"""

import io
import os
import sys
import tempfile
import types
from contextlib import redirect_stdout

import numpy as np
import soundfile as sf
import torch

# Allow running unit tests on headless CI/servers without PortAudio/pygame installed
for _mod in ("pyaudio", "pygame", "pydub"):
    try:
        __import__(_mod)
    except ImportError:
        sys.modules[_mod] = types.ModuleType(_mod)
if not hasattr(sys.modules["pydub"], "AudioSegment"):
    sys.modules["pydub"].AudioSegment = object

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from maai.batch import MaaiBatch  # noqa: E402
from maai.bc_encoder import (  # noqa: E402
    PROSODY_FEATURE_NAMES,
    BackchannelEncoder,
    BackchannelLibrary,
    SpeakerBaseline,
    _extract_raw_acoustic_scipy,
    _prosody_vector_from_stats,
)
from maai.input import Zero  # noqa: E402
from maai.model import Maai, MaaiMultiple  # noqa: E402
from maai.models.config import VapConfig  # noqa: E402
from maai.models.vap_bc_type import VapGPT_bc_type  # noqa: E402
from maai.output import ConsoleBar  # noqa: E402

LOCAL_MODEL = os.environ.get("MAAI_BC_TYPE_LOCAL_MODEL", "")
WAV1 = os.path.join(ROOT, "example", "wav_sample", "jpn_inoue_16k.wav")
WAV2 = os.path.join(ROOT, "example", "wav_sample", "jpn_sumida_16k.wav")


def _make_dummy_meta(k: int = 8) -> dict:
    return {
        "schema_version": "1.0",
        "language": "jp",
        "num_clusters": k,
        "emb_dim": 48,
        "clusters": [
            {
                "id": i,
                "id_1based": i + 1,
                "code": f"C{i + 1}",
                "label_ja": f"C{i + 1}: テストラベル{i + 1}",
                "label_en": f"C{i + 1}: test label {i + 1}",
                "short_name_ja": f"短縮{i + 1}",
                "short_name_en": f"short{i + 1}",
                "pragmatic_role_ja": f"役割{i + 1}",
                "pragmatic_role_en": f"role{i + 1}",
                "description_ja": f"説明{i + 1}",
                "description_en": f"desc{i + 1}",
                "prosody_summary": "dur=0.30s",
                "top_words": [{"word": "うん", "count": 10, "share": 0.5}],
            }
            for i in range(k)
        ],
    }


def _make_dummy_encoder_bundle(path: str, k: int = 8, seed: int = 0) -> None:
    rng = np.random.default_rng(seed)
    raw_c = rng.standard_normal((k, 48)).astype(np.float32)
    centroids = raw_c / np.maximum(np.linalg.norm(raw_c, axis=1, keepdims=True), 1e-8)
    bundle = {
        "format": "maai_bc_type_encoder_v1",
        "bc_type_meta": _make_dummy_meta(k),
        "bc_encoder_params": {
            "repr_type": "hybrid",
            "alpha_prosody": 0.5,
            "mimi_pca_dim": 32,
            "dyn_std_weight": 0.5,
            "dyn_delta_weight": 0.5,
            "soft_temperature": 0.15,
            "prosody_feature_names": list(PROSODY_FEATURE_NAMES),
            "mimi_scaler_mean": torch.zeros(1536, dtype=torch.float32),
            "mimi_scaler_scale": torch.ones(1536, dtype=torch.float32),
            "mimi_pca_mean": torch.zeros(1536, dtype=torch.float32),
            "mimi_pca_components": torch.from_numpy(rng.standard_normal((32, 1536)).astype(np.float32)),
            "prosody_scaler_mean": torch.zeros(16, dtype=torch.float32),
            "prosody_scaler_scale": torch.ones(16, dtype=torch.float32),
            "centroids": torch.from_numpy(centroids),
            "kmeans_centers": torch.from_numpy(centroids * 0.7),
            "default_mimi_baseline": torch.zeros(512, dtype=torch.float32),
            "default_prosody_baseline": {
                "f0_median_hz": 165.0,
                "int_median_db": 60.0,
                "spec_cent_median_hz": 1200.0,
            },
        },
    }
    torch.save(bundle, path)


class _StubMimi(torch.nn.Module):
    """Lightweight deterministic stand-in for transformers.MimiModel (24kHz -> 12.5Hz, 512d)."""

    def __init__(self):
        super().__init__()
        self.downsample = None

    def encoder(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, 1, samples) -> (B, 512, T) with hop=1920
        b, _, n = x.shape
        t = max(1, n // 1920)
        frames = x[:, 0, : t * 1920].reshape(b, t, 1920)
        # Deterministic projection of frame statistics into 512 channels
        feat = frames[:, :, :512]
        return feat.transpose(1, 2).contiguous()

    def encoder_transformer(self, x: torch.Tensor, return_dict: bool = True):
        return types.SimpleNamespace(last_hidden_state=x)


def _trim_cache(cache: dict, ctx_len: int) -> dict:
    trimmed = {}
    for k, (ks, vs) in cache.items():
        trimmed[k] = (
            [t[..., -(ctx_len - 1) :, :] if torch.is_tensor(t) and t.dim() >= 3 else t for t in ks],
            [t[..., -(ctx_len - 1) :, :] if torch.is_tensor(t) and t.dim() >= 3 else t for t in vs],
        )
    return trimmed


@torch.no_grad()
def test_vap_bc_type_stream_matches_batch():
    torch.manual_seed(7)
    conf = VapConfig()
    conf.encoder_type = "mimi"
    conf.frame_hz = 12.5
    conf.context_limit = 6
    model = VapGPT_bc_type(conf).double().eval()
    for mod in model.modules():
        if isinstance(mod, torch.nn.Linear):
            mod.weight.data.normal_(0.0, 0.1)

    x1 = torch.randn(1, 14, 512, dtype=torch.float64)
    x2 = torch.randn(1, 14, 512, dtype=torch.float64)

    batch_out = model.forward_batch(x1, x2)
    cache = None
    stream_frames = []
    for t in range(14):
        res, cache = model.forward(x1[:, t : t + 1], x2[:, t : t + 1], cache=cache)
        cache = _trim_cache(cache, conf.context_limit)
        stream_frames.append(res)

    for key in ("p_bc", "p_bc_detect", "p_bc_type", "bc_type_id", "bc_emb"):
        got = np.asarray([f[key] for f in stream_frames], dtype=np.float64)
        want = batch_out[key][0].double().numpy()
        assert got.shape == want.shape, f"{key}: {got.shape} vs {want.shape}"
        assert np.max(np.abs(got - want)) < 1e-9, f"{key} mismatch"

    # Unit norm check on bc_emb and simplex check on p_bc_type
    probs = batch_out["p_bc_type"][0].numpy()
    assert np.allclose(probs.sum(axis=-1), 1.0, atol=1e-9)
    norms = np.linalg.norm(batch_out["bc_emb"][0].numpy(), axis=-1)
    assert np.allclose(norms, 1.0, atol=1e-9)


def test_semantic_interpretation_and_console_bar():
    conf = VapConfig()
    conf.encoder_type = "mimi"
    model = VapGPT_bc_type(conf).eval()
    model.bc_type_meta = _make_dummy_meta(8)

    frame = {
        "t": 1700000000.0,
        "x1": [0.01] * 16,
        "x2": [0.02] * 16,
        "p_bc": 0.72,
        "p_bc_detect": 0.15,
        "p_bc_type": [0.05, 0.10, 0.50, 0.15, 0.05, 0.05, 0.05, 0.05],
        "bc_type_id": 2,
        "bc_emb": [0.0] * 48,
    }
    interp = model.interpret(frame, top_k=3, timing_threshold=0.5)
    assert interp["should_backchannel"] is True
    assert interp["predicted_id"] == 2
    assert interp["predicted_code"] == "C3"
    assert abs(interp["joint_probability"] - 0.36) < 1e-6
    assert len(interp["top_k"]) == 3
    assert [c["id"] for c in interp["top_k"]] == [2, 3, 1]
    assert len(model.cluster_labels("ja")) == 8

    buf = io.StringIO()
    with redirect_stdout(buf):
        ConsoleBar().update(frame)
    txt = buf.getvalue()
    assert "*bc_type C3" in txt
    assert "bc_type_pred" in txt
    assert "bc_emb" not in txt  # 48-d raw vector must not spam ConsoleBar


def test_backchannel_encoder_and_library_synthetic():
    sr = 16000
    t = np.linspace(0, 0.45, int(0.45 * sr), endpoint=False, dtype=np.float32)
    # Synthetic voiced rising tone (~180 Hz -> 240 Hz)
    f0_t = 180.0 + 60.0 * (t / 0.45)
    phase = 2.0 * np.pi * np.cumsum(f0_t) / sr
    wav_rising = (0.25 * np.sin(phase) + 0.08 * np.sin(2.0 * phase)).astype(np.float32)

    stats = _extract_raw_acoustic_scipy(wav_rising, sr=sr)
    vec = _prosody_vector_from_stats(stats, f0_ref=165.0, int_ref=60.0, sc_ref=1200.0)
    assert vec.shape == (16,)
    assert np.all(np.isfinite(vec))
    assert vec[3] > 0.0  # f0_c1_slope should be positive for rising pitch!

    with tempfile.TemporaryDirectory() as td:
        enc_pt = os.path.join(td, "enc.pt")
        _make_dummy_encoder_bundle(enc_pt, k=8)
        enc = BackchannelEncoder(
            lang="jp",
            local_model=enc_pt,
            device="cpu",
            prosody_backend="scipy",
            mimi_model=_StubMimi(),
        )
        base = enc.compute_speaker_baseline([wav_rising, wav_rising], sr=sr)
        assert isinstance(base, SpeakerBaseline)
        assert base.mimi_mean.shape == (512,)

        out = enc.encode(wav_rising, sr=sr, speaker_baseline=base)
        assert out["embedding"].shape == (48,)
        assert abs(float(np.linalg.norm(out["embedding"])) - 1.0) < 1e-5
        assert out["cluster_probs"].shape == (8,)
        assert abs(float(out["cluster_probs"].sum()) - 1.0) < 1e-5
        assert 0 <= out["cluster_id"] < 8
        assert out["cluster_info"]["code"] == f"C{out['cluster_id'] + 1}"

        interp_emb = enc.interpret_embedding(out["embedding"], top_k=3)
        assert interp_emb["cluster_id"] == out["cluster_id"]

        # Library add, match (dict / emb / int), save & reload
        lib = BackchannelLibrary(encoder=enc)
        wav_short = (0.15 * np.sin(2.0 * np.pi * 140.0 * t[: int(0.15 * sr)])).astype(np.float32)
        lib.add_waveform(wav_rising, sr=sr, key="rising_aa", text="ああ")
        lib.add_waveform(wav_short, sr=sr, key="short_un", text="うん")

        lib_path = os.path.join(td, "lib.pt")
        lib.save(lib_path)
        lib2 = BackchannelLibrary.load(lib_path)
        assert len(lib2.items) == 2

        q = {"p_bc": 0.9, "p_bc_type": out["cluster_probs"].tolist(), "bc_emb": out["embedding"].tolist()}
        hits = lib2.match(q, top_k=2)
        assert hits[0]["key"] == "rising_aa"
        assert len(lib2.match(out["embedding"], top_k=1)) == 1
        assert len(lib2.match(out["cluster_id"], top_k=1)) == 1


def _load_wav16(path: str, max_sec: float = 4.0) -> np.ndarray:
    wav, sr = sf.read(path, dtype="float32")
    if wav.ndim > 1:
        wav = wav[:, 0]
    assert sr == 16000
    return wav[: int(max_sec * sr)]


def _feed_realtime_maai(m: Maai, w1: np.ndarray, w2: np.ndarray) -> list:
    hop = m.audio_samples_per_frame
    n = min(len(w1), len(w2)) // hop
    out = []
    for i in range(n):
        m.process(w1[i * hop : (i + 1) * hop], w2[i * hop : (i + 1) * hop])
        while not m.result_dict_queue.empty():
            out.append(m.get_result())
    return out


def test_real_model_e2e_realtime_vs_batch_and_multiple():
    if not LOCAL_MODEL or not os.path.exists(LOCAL_MODEL):
        return
    if not (os.path.exists(WAV1) and os.path.exists(WAV2)):
        return

    w1 = _load_wav16(WAV1, max_sec=4.0)
    w2 = _load_wav16(WAV2, max_sec=4.0)

    # 1) Real-time Maai (PyTorch Mimi) vs MaaiBatch (PyTorch Mimi): strict frame-by-frame parity!
    maai_pt = Maai(
        mode="bc_type",
        lang="jp",
        frame_rate=12.5,
        context_len_sec=20,
        audio_ch1=Zero(),
        audio_ch2=Zero(),
        device="cpu",
        model_type="normal-ver2",
        use_mimi_onnx=False,
        local_model=LOCAL_MODEL,
    )
    rt_frames = _feed_realtime_maai(maai_pt, w1, w2)
    assert len(rt_frames) > 20

    batch = MaaiBatch(
        mode="bc_type",
        lang="jp",
        frame_rate=12.5,
        context_len_sec=20,
        device="cpu",
        model_type="normal-ver2",
        local_model=LOCAL_MODEL,
        drop_first_frame=False,
    )
    b_out = batch.process(w1, w2)
    assert len(rt_frames) == len(b_out["p_bc"])

    for key in ("p_bc", "p_bc_detect", "p_bc_type", "bc_emb"):
        rt_arr = np.asarray([f[key] for f in rt_frames], dtype=np.float32)
        diff = float(np.max(np.abs(rt_arr - b_out[key])))
        print(f"  [E2E PyTorch Mimi] Maai vs MaaiBatch [{key}]: max_diff={diff:.2e}")
        assert diff < 1e-4, f"E2E parity mismatch on {key}: {diff}"

    interp_rt = maai_pt.interpret_bc_type(rt_frames[-1], top_k=3)
    interp_bt = batch.interpret_bc_type(MaaiBatch.to_frames(b_out)[-1], top_k=3)
    assert interp_rt["predicted_code"] == interp_bt["predicted_code"]
    print(f"  [E2E Interpret] last frame: p_bc={interp_rt['p_bc']:.3f}, pred={interp_rt['predicted_code']} ({interp_rt['short_name_ja']})")

    # 2) MaaiMultiple sharing a single PyTorch Mimi encoder across two sub-models
    multi = MaaiMultiple(
        configs=[
            {"mode": "bc_type", "lang": "jp", "label": "bc_a", "local_model": LOCAL_MODEL},
            {"mode": "bc_type", "lang": "jp", "label": "bc_b", "local_model": LOCAL_MODEL},
        ],
        frame_rate=12.5,
        context_len_sec=20,
        audio_ch1=Zero(),
        audio_ch2=Zero(),
        device="cpu",
        model_type="normal-ver2",
        use_mimi_onnx=False,
    )
    m_frames = _feed_realtime_maai(multi, w1[: 16000 * 2], w2[: 16000 * 2])
    assert len(m_frames) > 10
    d_multi = float(np.max(np.abs(np.asarray(m_frames[-1]["bc_a"]["p_bc_type"]) - np.asarray(m_frames[-1]["bc_b"]["p_bc_type"]))))
    assert d_multi < 1e-6
    print(f"  [E2E MaaiMultiple] frames={len(m_frames)}, sub-model diff={d_multi:.2e}")

    # 3) Real-time Maai with ONNX Mimi (if onnxruntime is available)
    try:
        import onnxruntime  # noqa: F401
        has_ort = True
    except ImportError:
        has_ort = False
    if has_ort:
        maai_onnx = Maai(
            mode="bc_type",
            lang="jp",
            frame_rate=12.5,
            context_len_sec=20,
            audio_ch1=Zero(),
            audio_ch2=Zero(),
            device="cpu",
            model_type="normal-ver2",
            use_mimi_onnx=True,
            mimi_onnx_precision="fp32",
            local_model=LOCAL_MODEL,
        )
        onnx_frames = _feed_realtime_maai(maai_onnx, w1[: 16000 * 2], w2[: 16000 * 2])
        assert len(onnx_frames) > 10
        # ONNX skips first frame; compare against b_out[1:]
        d_onnx_bc = float(np.max(np.abs(
            np.asarray([f["p_bc"] for f in onnx_frames]) - b_out["p_bc"][1 : 1 + len(onnx_frames)]
        )))
        d_onnx_cl = float(np.max(np.abs(
            np.asarray([f["p_bc_type"] for f in onnx_frames]) - b_out["p_bc_type"][1 : 1 + len(onnx_frames)]
        )))
        print(f"  [E2E ONNX Mimi] frames={len(onnx_frames)}, vs PyTorch batch: p_bc={d_onnx_bc:.2e}, p_bc_type={d_onnx_cl:.2e}")
        assert d_onnx_bc < 5e-2 and d_onnx_cl < 5e-2


def _tiny_v3_bc_type(seed: int = 0, window: int = 20) -> dict:
    """Build a small random v3 bc_type checkpoint (CPC12) with no external files."""
    from maai.models.vap_bc_type import VapBCTypeV3

    torch.manual_seed(seed)
    config = {
        "encoders": ["cpc12"],
        "dim": 32,
        "heads": 2,
        "ch_layers": 1,
        "cross_layers": 1,
        "cross_norm": True,
        "dff_k": 3,
        "vap_bins": [0.24, 0.48, 0.72, 0.96],
        "window": window,
        "input_delay_samples": 0,
        "bc_type": {
            "num_clusters": 8,
            "bc_head_hidden": 32,
            "emb_dim": 48,
            "dual_stream_bc_head": 1,
            "dropout": 0.0,
        },
    }
    model = VapBCTypeV3(config, {})
    with torch.no_grad():
        for p in model.parameters():
            p.add_(0.05 * torch.randn_like(p))
    sd = {k: v.clone() for k, v in model.state_dict().items() if not k.startswith("objective.")}
    meta = {
        "clusters": [
            {
                "id": i,
                "id_1based": i + 1,
                "code": f"C{i + 1}",
                "label_ja": f"C{i + 1}テスト",
                "label_en": f"C{i + 1} test",
                "short_name_ja": f"C{i + 1}短",
                "short_name_en": f"C{i + 1}s",
                "pragmatic_role_ja": "テスト",
                "pragmatic_role_en": "test",
                "description_ja": "",
                "description_en": "",
                "prosody_summary": "",
                "top_words": [{"word": "うん", "count": 10}],
            }
            for i in range(8)
        ]
    }
    return {
        "format": "maai_v3_bc_type",
        "name": f"tiny_bc_type_v3_{seed}",
        "config": config,
        "state_dict": sd,
        "assets": {},
        "bc_type_meta": meta,
    }


@torch.no_grad()
def test_v3_bc_type_stream_matches_batch_and_multiple():
    """Verify VapBCTypeV3 streaming == batch, MaaiMultiple, interpret_bc_type, and mode safety."""
    from maai.input import Chunk
    from maai.models.vap_v3 import VapV3

    obj = _tiny_v3_bc_type(seed=7, window=20)
    rng = np.random.default_rng(123)
    n_samples = 16000 * 3  # 3.0 s -> 37 frames (> window=20, exercises KV-cache trimming)
    t = np.arange(n_samples) / 16000.0
    a = (0.1 * rng.standard_normal(n_samples) + 0.25 * np.sin(2 * np.pi * 190 * t)).astype(np.float32)
    b = (0.1 * rng.standard_normal(n_samples) + 0.25 * np.sin(2 * np.pi * 310 * t)).astype(np.float32)

    # 1) Streaming Maai (10 ms chunks) vs MaaiBatch
    maai = Maai(mode="bc_type", lang="jp", model_type="ver3", audio_ch1=Chunk(), audio_ch2=Chunk(), local_model=obj)
    for s in range(0, n_samples - 159, 160):
        maai.process(a[s : s + 160], b[s : s + 160])
    rt_frames = []
    while not maai.result_dict_queue.empty():
        rt_frames.append(maai.get_result())

    batch = MaaiBatch(mode="bc_type", lang="jp", model_type="ver3", local_model=obj)
    b_out = batch.process(a, b)
    assert len(rt_frames) == len(b_out["p_bc"]) == n_samples // 1280
    assert np.issubdtype(b_out["bc_type_id"].dtype, np.integer), f"Expected int dtype, got {b_out['bc_type_id'].dtype}"

    for key in ("p_bc", "p_bc_detect", "p_bc_type", "bc_emb"):
        rt_arr = np.asarray([f[key] for f in rt_frames], dtype=np.float64)
        bt_arr = np.asarray(b_out[key], dtype=np.float64)
        diff = float(np.max(np.abs(rt_arr - bt_arr)))
        assert diff < 2e-5, f"v3 bc_type stream vs batch mismatch on {key}: {diff:.2e}"
    assert np.array_equal([f["bc_type_id"] for f in rt_frames], b_out["bc_type_id"])

    # Semantic interpretation works on both Maai and MaaiBatch
    interp_rt = maai.interpret_bc_type(rt_frames[-1], top_k=3)
    interp_bt = batch.interpret_bc_type(MaaiBatch.to_frames(b_out)[-1], top_k=3)
    assert interp_rt["predicted_code"] == interp_bt["predicted_code"]
    assert interp_rt["label_ja"].endswith("テスト")

    # 2) MaaiMultiple with v3 vap + v3 bc_type
    torch.manual_seed(99)
    vap_cfg = {k: v for k, v in obj["config"].items() if k != "bc_type"}
    vap_m = VapV3(vap_cfg, {})
    vap_obj = {
        "format": "maai_v3",
        "name": "tiny_vap_v3",
        "config": vap_cfg,
        "state_dict": {k: v.clone() for k, v in vap_m.state_dict().items() if not k.startswith("objective.")},
        "assets": {},
    }
    multi = MaaiMultiple(
        configs=[
            {"mode": "vap", "lang": "jp", "model_type": "ver3", "local_model": vap_obj, "label": "vap_v3"},
            {"mode": "bc_type", "lang": "jp", "model_type": "ver3", "local_model": obj, "label": "bc_v3"},
        ],
        audio_ch1=Chunk(),
        audio_ch2=Chunk(),
    )
    for s in range(0, n_samples - 159, 160):
        multi.process(a[s : s + 160], b[s : s + 160])
    m_frames = []
    while not multi.result_dict_queue.empty():
        m_frames.append(multi.get_result())
    assert len(m_frames) == len(rt_frames)
    for key in ("p_bc", "p_bc_detect", "p_bc_type", "bc_emb"):
        d = float(np.max(np.abs(
            np.asarray([f["bc_v3"][key] for f in m_frames]) - np.asarray([f[key] for f in rt_frames])
        )))
        assert d < 1e-6, f"MaaiMultiple v3 bc_type mismatch on {key}: {d:.2e}"
    interp_m = multi.interpret_bc_type(m_frames[-1], label="bc_v3")
    assert interp_m["predicted_code"] == interp_rt["predicted_code"]

    # 3) MaaiBatch with configs=[vap_v3, bc_type_v3]
    b_multi = MaaiBatch(
        configs=[
            {"mode": "vap", "lang": "jp", "model_type": "ver3", "local_model": vap_obj, "label": "vap_v3"},
            {"mode": "bc_type", "lang": "jp", "model_type": "ver3", "local_model": obj, "label": "bc_v3"},
        ]
    )
    bm_out = b_multi.process(a, b)
    assert np.max(np.abs(bm_out["bc_v3"]["p_bc_type"] - b_out["p_bc_type"])) < 1e-6
    interp_bm = b_multi.interpret_bc_type(MaaiBatch.to_frames(bm_out)[-1], label="bc_v3")
    assert interp_bm["predicted_code"] == interp_bt["predicted_code"]

    # 4) Mode / checkpoint format mismatch raises ValueError
    try:
        Maai(mode="vap", lang="jp", model_type="ver3", audio_ch1=Chunk(), audio_ch2=Chunk(), local_model=obj)
        raise AssertionError("Expected ValueError for maai_v3_bc_type checkpoint in mode='vap'")
    except ValueError:
        pass


if __name__ == "__main__":
    test_vap_bc_type_stream_matches_batch()
    print("PASS: test_vap_bc_type_stream_matches_batch")
    test_semantic_interpretation_and_console_bar()
    print("PASS: test_semantic_interpretation_and_console_bar")
    test_backchannel_encoder_and_library_synthetic()
    print("PASS: test_backchannel_encoder_and_library_synthetic")
    test_v3_bc_type_stream_matches_batch_and_multiple()
    print("PASS: test_v3_bc_type_stream_matches_batch_and_multiple")
    if LOCAL_MODEL:
        test_real_model_e2e_realtime_vs_batch_and_multiple()
        print("PASS: test_real_model_e2e_realtime_vs_batch_and_multiple")
    print("ALL tests/test_bc_type.py PASSED!")
