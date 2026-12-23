"""Tests of the v3 models (maai.models.vap_v3) in Maai, MaaiMultiple and MaaiBatch.

Always run (a small random v3 model with the CPC encoder, no files needed):
  - Maai.process (fed 10 ms at a time) == MaaiBatch.process frame by frame,
    over more steps than the attention window (the KV cache is trimmed)
  - VapV3.forward_batch does not depend on its chunk length
  - MaaiBatch.process_many: padding a shorter recording does not change it
  - MaaiMultiple with two v3 models == each model in its own Maai
  - MaaiBatch with two v3 models in ``configs`` == each model alone

Run: python tests/test_v3.py   (or pytest tests/test_v3.py)
"""
import io
import os
import sys
from contextlib import redirect_stdout

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from maai.batch import MaaiBatch  # noqa: E402
from maai.input import Chunk  # noqa: E402
from maai.model import Maai, MaaiMultiple  # noqa: E402
from maai.models.vap_v3 import VapV3  # noqa: E402

KEYS = ("p_now", "p_future", "vad", "p_bins", "p_bins_now", "p_bins_future")
WINDOW = 20  # attention window (steps); the tests run longer than this


def _tiny_v3(seed: int) -> dict:
    """A random v3 checkpoint (CPC encoder, small trunk) in the exported format."""
    torch.manual_seed(seed)
    config = {"encoders": ["cpc12"], "dim": 32, "heads": 2, "ch_layers": 1, "cross_layers": 1, "cross_norm": True,
              "dff_k": 3, "vap_bins": [0.24, 0.48, 0.72, 0.96], "window": WINDOW, "input_delay_samples": 0}
    model = VapV3(config, {})
    with torch.no_grad():
        for p in model.parameters():  # larger than the default init so that the outputs vary
            p.add_(0.05 * torch.randn_like(p))
    sd = {k: v.clone() for k, v in model.state_dict().items() if not k.startswith("objective.")}
    return {"format": "maai_v3", "name": f"tiny{seed}", "config": config, "state_dict": sd, "assets": {}}


def _wave(seconds: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = int(seconds * 16000)
    t = np.arange(n) / 16000
    return (0.1 * rng.standard_normal(n) + 0.2 * np.sin(2 * np.pi * (150 + 50 * seed) * t) * (np.sin(2 * np.pi * 0.7 * t) > 0)).astype(np.float32)


def _stream(make, a, b):
    """Feed 10 ms at a time (as live input) and collect every result."""
    with redirect_stdout(io.StringIO()):
        m = make()
        for s in range(0, len(a) - 159, 160):
            m.process(a[s : s + 160], b[s : s + 160])
    out = []
    while not m.result_dict_queue.empty():
        out.append(m.get_result())
    return out


def _maai(obj):
    return lambda: Maai(mode="vap", lang="jp", model_type="normal-ver3", audio_ch1=Chunk(), audio_ch2=Chunk(), local_model=obj,
                        return_p_bins=True)


def _assert_close(frames, batch_out, tol=2e-5, label=""):
    n = len(frames)
    assert n > WINDOW + 5, n
    for k in KEYS:
        rt = np.asarray([f[k] for f in frames], dtype=np.float64)
        bt = np.asarray(batch_out[k][:n], dtype=np.float64)
        d = np.abs(rt - bt).max()
        assert d < tol, f"{label}{k}: max abs diff {d:.2e}"


@torch.no_grad()
def test_stream_matches_batch():
    obj = _tiny_v3(0)
    a, b = _wave(4.0, 1), _wave(4.0, 2)
    frames = _stream(_maai(obj), a, b)
    with redirect_stdout(io.StringIO()):
        out = MaaiBatch(mode="vap", lang="jp", model_type="normal-ver3", local_model=obj, return_p_bins=True).process(a, b)
    assert len(frames) == len(out["end_sample"]) == len(a) // 1280
    assert np.array_equal(out["end_sample"], (np.arange(len(frames)) + 1) * 1280)
    _assert_close(frames, out, label="stream vs batch: ")


@torch.no_grad()
def test_forward_batch_chunk_invariance():
    with redirect_stdout(io.StringIO()):
        from maai.models.vap_v3 import load_v3

        model = load_v3(_tiny_v3(0), "cpu")
    x1, x2 = torch.randn(2, 70, 32), torch.randn(2, 70, 32)
    full = model.forward_batch(x1, x2, chunk=1000)
    small = model.forward_batch(x1, x2, chunk=7)
    for k in KEYS:
        assert torch.allclose(full[k], small[k], atol=1e-5), k


@torch.no_grad()
def test_process_many_padding():
    obj = _tiny_v3(0)
    a, b = _wave(4.0, 1), _wave(4.0, 2)
    n = 1280 * 17 + 300
    with redirect_stdout(io.StringIO()):
        batch = MaaiBatch(mode="vap", lang="jp", local_model=obj, return_p_bins=True)
    alone = batch.process(a[:n], b[:n])
    both = batch.process_many([(a, b), (a[:n], b[:n])])
    assert len(both[1]["end_sample"]) == 17
    for k in KEYS:
        assert np.abs(both[1][k] - alone[k]).max() < 1e-6, k
        assert np.abs(both[0][k][:17] - alone[k]).max() < 1e-5, k


@torch.no_grad()
def test_maai_multiple_with_v3():
    o1, o2 = _tiny_v3(0), _tiny_v3(1)
    a, b = _wave(3.0, 3), _wave(3.0, 4)
    ref1, ref2 = _stream(_maai(o1), a, b), _stream(_maai(o2), a, b)
    multi = _stream(lambda: MaaiMultiple(configs=[{"mode": "vap", "lang": "jp", "local_model": o1, "label": "m1", "return_p_bins": True},
                                                  {"mode": "vap", "lang": "jp", "local_model": o2, "label": "m2", "return_p_bins": True}],
                                         audio_ch1=Chunk(), audio_ch2=Chunk()), a, b)
    assert len(multi) == len(ref1) == len(ref2)
    for label, ref in (("m1", ref1), ("m2", ref2)):
        for k in KEYS:
            d = np.abs(np.asarray([r[label][k] for r in multi]) - np.asarray([r[k] for r in ref])).max()
            assert d < 1e-6, (label, k, d)


@torch.no_grad()
def test_batch_configs_with_v3():
    o1, o2 = _tiny_v3(0), _tiny_v3(1)
    a, b = _wave(3.0, 3), _wave(3.0, 4)
    with redirect_stdout(io.StringIO()):
        both = MaaiBatch(configs=[{"mode": "vap", "lang": "jp", "local_model": o1, "label": "m1", "return_p_bins": True},
                                  {"mode": "vap", "lang": "jp", "local_model": o2, "label": "m2", "return_p_bins": True}]).process(a, b)
        one = MaaiBatch(mode="vap", lang="jp", local_model=o2, return_p_bins=True).process(a, b)
    assert np.array_equal(both["end_sample"], one["end_sample"])
    for k in KEYS:
        assert np.abs(both["m2"][k] - one[k]).max() < 1e-6, k


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"{name}: ok")
