"""MaAI v3 VAP models (12.5 Hz, frozen encoders + weighted layer sum + VAP trunk).

A v3 checkpoint is a single file written by the training side's export script
(``format == "maai_v3"``) that holds the model configuration and every weight,
including the frozen encoder, so nothing else is downloaded::

    {"format": "maai_v3", "config": {...}, "state_dict": {...}, "assets": {...}}

Architecture (``config``):

* ``encoders``: list of encoder names. Supported: ``"cpc12"`` (the VAP CPC
  encoder at 50 Hz, four consecutive frames concatenated into one 12.5 Hz step;
  strictly causal, no delay) and ``"mimi"`` (Mimi's SEANet output and its eight
  transformer layers, two 25 Hz frames concatenated per step, run as a streaming
  ONNX graph carried in ``assets``; the input is delayed by
  ``input_delay_samples`` = 80 (5 ms) as in the evaluation).
* every encoder's layers are layer-normalised (no affine), mixed with
  ``softmax(layer_logits)``, projected to ``dim``; the projections of all
  encoders are summed and passed through ReLU.
* trunk: a per-channel GPT (``ch_layers``) and a cross-channel GPTStereo
  (``cross_layers``) with ALiBi, attention limited to the newest ``window``
  steps, and LayerNorm on the other channel before the cross-attention keys and
  values (``cross_norm``).
* heads: 256-class VAP projection over ``vap_bins`` (seconds) and per-speaker VAD.

Streaming is exact: :meth:`VapV3.encode_audio` keeps the encoder state between
calls and emits the same features as a whole-conversation forward pass (the CPC
convolutions see the 320 samples that :class:`maai.Maai` keeps before every
chunk, the LSTM keeps its state, and the causal down-sampling convolution
keeps its left context), and :meth:`VapV3.forward` with the KV cache trimmed to
``window - 1`` past steps (what :class:`maai.Maai` does with
``context_len_sec = window / 12.5``) reproduces the windowed attention.

Whole recordings (:class:`maai.MaaiBatch` with ``local_model=``, or :meth:`VapV3.process_batch`) run every encoder
in PyTorch over the whole sequence (``offline``; Mimi from ``transformers`` and the Nemotron encoder weights from
the Hugging Face Hub are loaded on first use) and the trunk in chunks with the same KV cache, on CPU or GPU. The
values are those of the stream (float32). The teacher (``format == "maai_v3_teacher"``) is in ``vap_teacher.py``
and is loaded through :func:`load_v3` as well.
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..encoder_components import CPCAR, CPCEncoder, CPCModel, LayerNorm
from ..modules import GPT, GPTStereo, TransformerLayer, TransformerStereoLayer
from ..objective import ObjectiveVAP

V3_FORMAT = "maai_v3"
V3_BC_TYPE_FORMAT = "maai_v3_bc_type"
FRAME_HZ = 12.5
SAMPLES_PER_STEP = 1280  # 16 kHz samples per 12.5 Hz step


V3_FORMATS = (V3_FORMAT, "maai_v3_teacher", V3_BC_TYPE_FORMAT)  # students, teacher, and v3 bc_type


def is_v3_checkpoint(obj) -> bool:
    return isinstance(obj, dict) and obj.get("format") in V3_FORMATS


def v3_checkpoint_mode(obj) -> str:
    """Return the MaAI mode handled by a v3 checkpoint dict (``'vap'`` or ``'bc_type'``)."""
    if isinstance(obj, dict) and obj.get("format") == V3_BC_TYPE_FORMAT:
        return "bc_type"
    return "vap"


NEMOTRON_ONNX_PRECISIONS = ("nb8", "fp32", "torch")


def runtime_options(conf=None, device: str = "cpu", streaming: bool = True) -> dict:
    """Run-time settings of the v3 encoders, taken from the ``Maai`` / ``MaaiMultiple`` / ``MaaiBatch`` arguments
    (``conf``, a :class:`maai.models.config.VapConfig`), with the same meaning as for the Mimi models:

    * ``mimi_onnx_fp32_path`` / ``mimi_onnx_fp32_meta_path``: a local copy of the all-layer Mimi graph
      (``continuous_mimi_alllayers_b2_fp32.onnx``); otherwise it is downloaded from ``continuous-mimi-onnx``.
    * ``mimi_onnx_cpu_intra_threads`` (default 2), ``mimi_onnx_cpu_inter_threads`` (1), ``mimi_onnx_allow_spinning``.
    * ``nemotron_onnx_precision``: like ``mimi_onnx_precision``: ``"nb8"`` (8-bit weight products, about 2x faster;
      CPU only, the default there), ``"fp32"`` (the default on CUDA), or ``"torch"`` (the PyTorch encoder; slow).
      ``nemotron_onnx_cpu_intra_threads`` (default 4).
    * ``nemotron_onnx_dir``: a local copy of one model folder of ``nemotron-streaming-onnx``
      (``ring_fp32.onnx``, ``ring_nb8.onnx`` with their ``.data`` files, ``ring_state.pt``).
    * ``mimi_onnx_hf_cache_dir`` / ``mimi_onnx_hf_force_download`` (``cache_dir`` / ``force_download``).

    On CUDA both graphs run with the CUDA execution provider in FP32, as ``EncoderMimiOnnx`` does (the Nemotron
    caches stay on the GPU); the 8-bit Nemotron graph is for the CPU only, like the INT8 Mimi graph.
    """
    def g(k, d=None):
        v = getattr(conf, k, None) if conf is not None else None
        return d if v is None else v

    cuda = str(device).startswith("cuda")
    prec = g("nemotron_onnx_precision")
    prec = ("fp32" if cuda else "nb8") if prec is None else str(prec).strip().lower()
    if prec not in NEMOTRON_ONNX_PRECISIONS:
        raise ValueError(f"nemotron_onnx_precision must be one of {NEMOTRON_ONNX_PRECISIONS}, got {prec!r}.")
    if cuda and prec == "nb8" and streaming:
        raise ValueError("nemotron_onnx_precision='nb8' is not supported with CUDA. Use 'fp32' on CUDA.")
    return {
        "device": str(device),
        "streaming": bool(streaming),  # False: whole-recording inference only (no streaming graphs are loaded)
        "use_mimi_onnx": bool(int(g("mimi_use_onnx", 1))),
        "mimi_onnx_precision": str(g("mimi_onnx_precision", "fp32")).strip().lower(),
        "mimi_onnx_path": g("mimi_onnx_fp32_path"), "mimi_onnx_meta_path": g("mimi_onnx_fp32_meta_path"),
        "mimi_threads": int(g("mimi_onnx_cpu_intra_threads", 2)), "mimi_inter_threads": int(g("mimi_onnx_cpu_inter_threads", 1)),
        "allow_spinning": bool(g("mimi_onnx_allow_spinning", False)),
        "nemotron_precision": prec, "nemotron_threads": int(g("nemotron_onnx_cpu_intra_threads", 4)),
        "nemotron_dir": g("nemotron_onnx_dir"),
        "cache_dir": g("mimi_onnx_hf_cache_dir"), "force_download": bool(g("mimi_onnx_hf_force_download", False)),
    }


def _ort_session(src, intra: int, inter: int, allow_spinning: bool, device: str = "cpu"):
    """ONNX Runtime session set up like ``EncoderMimiOnnx`` (CUDA provider on CUDA, else CPU with the given threads)."""
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    if str(device).startswith("cuda") and "CUDAExecutionProvider" in ort.get_available_providers():
        # same CUDA options as EncoderMimiOnnx (ONNX Runtime's defaults otherwise, incl. TF32 matrix products)
        providers = [("CUDAExecutionProvider", {"do_copy_in_default_stream": "1", "cudnn_conv_use_max_workspace": "1"}),
                     "CPUExecutionProvider"]
    else:
        so.intra_op_num_threads = max(1, int(intra))
        so.inter_op_num_threads = max(1, int(inter))
        spin = "1" if allow_spinning else "0"
        so.add_session_config_entry("session.intra_op.allow_spinning", spin)
        so.add_session_config_entry("session.inter_op.allow_spinning", spin)
        providers = ["CPUExecutionProvider"]
    return ort.InferenceSession(src, so, providers=providers)


def _hub_download(repo_id: str, filename: str, rt: dict) -> str:
    from huggingface_hub import hf_hub_download

    return hf_hub_download(repo_id=repo_id, filename=filename, cache_dir=rt.get("cache_dir"), force_download=rt.get("force_download", False))


# --------------------------------------------------------------------------- trunk
class _CrossNormLayer(TransformerLayer):
    """TransformerLayer whose cross-attention keys/values come from a normalised source."""

    def forward(self, x, src=None, mask=None, past_k=None, past_v=None, past_k_c=None, past_v_c=None):
        ln = getattr(self, "ln_src_kv", None)
        if src is not None and ln is not None:
            src = ln(src)
        return super().forward(x, src, mask, past_k, past_v, past_k_c, past_v_c)


class _CrossNormStereoLayer(TransformerStereoLayer, _CrossNormLayer):
    def __init__(self, *args, cross_norm: bool = True, **kwargs):
        super().__init__(*args, **kwargs)
        self.ln_src_kv = nn.LayerNorm(self.dim) if cross_norm else None


class GPTStereoCrossNorm(GPTStereo):
    def __init__(self, *args, cross_norm: bool = True, **kwargs):
        self.cross_norm = cross_norm  # read by _build_layers (called from GPT.__init__)
        super().__init__(*args, **kwargs)

    def _build_layers(self):
        self.layers = nn.ModuleList(
            _CrossNormStereoLayer(
                dim=self.dim,
                ffn_dim=self.dff,
                num_heads=self.num_heads,
                ffn_activation=self.activation,
                dropout=self.dropout,
                cross_attention=True,
                context_limit=self.context_limit,
                cross_norm=self.cross_norm,
            )
            for _ in range(self.num_layers)
        )
        self.combinator = None
        if getattr(self, "use_combinator", True):
            from ..modules import Combinator

            self.combinator = Combinator(dim=self.dim, activation="GELU")


# --------------------------------------------------------------------------- encoders
class CPC12Core(nn.Module):
    """Frozen CPC (gEncoder + LSTM) and the trained causal down-sampling to 50 Hz.

    Parameter names follow the training side (``enc.encoder.*``, ``enc.downsample.*``).
    """

    layers = ("cpc",)

    def __init__(self, hidden: int = 256):
        super().__init__()
        enc = nn.Module()
        enc.encoder = CPCModel(CPCEncoder(hidden, "layerNorm"), CPCAR(hidden, hidden, False, 1, mode="LSTM"))
        # Rearrange, Conv1d (k=5, s=2; the causal left padding is applied by the streamer), LayerNorm, GELU, Rearrange
        from einops.layers.torch import Rearrange

        enc.downsample = nn.Sequential(
            Rearrange("b t d -> b d t"), nn.Conv1d(hidden, hidden, 5, stride=2), LayerNorm(hidden), nn.GELU(),
            Rearrange("b d t -> b t d"),
        )
        self.enc = enc
        self.hidden = hidden
        self.out_dim = 4 * hidden

    @torch.no_grad()
    def offline(self, w: torch.Tensor, weights: torch.Tensor, delay: int = 0, conv_chunk: int = 6000, margin: int = 50) -> torch.Tensor:
        """Whole recordings ``w`` [M, S] -> [M, S // 1280, 4 * hidden] (layer-normalised; one layer).

        Same values as :class:`CPC12Stream`: the convolutions (100 Hz) run ``conv_chunk`` frames at a time with
        ``margin`` frames on both sides (their receptive field is about 3 frames), the LSTM runs over the whole
        sequence (20,000 frames per call, state carried), and the causal down-sampling gets 4 zero frames in front.
        """
        enc = self.enc
        T = w.shape[-1] // SAMPLES_PER_STEP
        x = F.pad(w[:, : T * SAMPLES_PER_STEP].float(), (delay, 0))[:, None, : T * SAMPLES_PER_STEP]
        n100 = T * 8
        zs = []
        for st in range(0, n100, conv_chunk):
            en = min(st + conv_chunk, n100)
            a, b = max(st - margin, 0), min(en + margin, n100)
            zs.append(enc.encoder.gEncoder(x[..., a * 160 : b * 160])[..., st - a : en - a])
        z = torch.cat(zs, -1).transpose(1, 2)
        outs, h = [], None
        for st in range(0, z.shape[1], 20000):
            o, h = enc.encoder.gAR.baseNet(z[:, st : st + 20000], h)
            outs.append(o)
        g = torch.cat(outs, 1)
        g = torch.cat([g.new_zeros(g.shape[0], 4, g.shape[-1]), g], 1)
        y = enc.downsample(g)[:, : 4 * T].reshape(w.shape[0], T, -1)
        return F.layer_norm(y.float(), y.shape[-1:]) * weights[0]


class CPC12Stream(nn.Module):
    """Streaming wrapper around a shared :class:`CPC12Core` (one per channel).

    ``forward(x)`` takes the chunk that :class:`maai.Maai` passes to the encoder:
    ``padding`` samples already seen in the previous call followed by new samples.
    It returns ``[B, n, 1, 4 * hidden]`` for every complete 12.5 Hz step (``n`` is
    usually 1; leftover samples are kept for the next call).
    """

    def __init__(self, core: CPC12Core, padding: int = 320):
        super().__init__()
        self._core = (core,)  # not registered: the weights live in VapV3
        self.padding = padding
        self.reset_streaming_state()

    @property
    def core(self) -> CPC12Core:
        return self._core[0]

    def reset_streaming_state(self):
        self.audio = None  # all samples not yet consumed + 320 samples of history
        self.n_steps = 0  # emitted 12.5 Hz steps
        self.h = None  # LSTM state (h, c)
        self.ds_ctx = None  # LSTM outputs kept as the down-sampling convolution's left context

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 3:
            x = x[:, 0]
        new = x[:, self.padding:]
        self.audio = new if self.audio is None else torch.cat([self.audio, new], -1)
        hop = SAMPLES_PER_STEP
        # history kept in self.audio before the first unconsumed sample
        hist = 0 if self.n_steps == 0 else 320
        n = (self.audio.shape[-1] - hist) // hop
        if n == 0:
            return self.audio.new_zeros(self.audio.shape[0], 0, 1, self.core.out_dim)
        enc = self.core.enc
        if self.n_steps == 0:
            # Signal start: same zero padding as a whole-conversation pass. Frames 0 .. 8n-2.
            z = enc.encoder.gEncoder(self.audio[:, None, : n * hop])[..., : 8 * n - 1]
        else:
            # Window starts 2 frames (320 samples) before the first new frame 8t-1; drop the first
            # (boundary-affected) frame. Frames 8t-1 .. 8(t+n)-2.
            z = enc.encoder.gEncoder(self.audio[:, None, : hist + n * hop])[..., 1 : 1 + 8 * n]
        z = z.transpose(1, 2)
        g, self.h = enc.encoder.gAR.baseNet(z, self.h)
        if self.ds_ctx is None:
            self.ds_ctx = g.new_zeros(g.shape[0], 4, g.shape[-1])  # causal left padding (4 zero frames)
        seq = torch.cat([self.ds_ctx, g], 1)
        y = enc.downsample(seq)  # [B, 4n, hidden] (valid convolution)
        self.ds_ctx = seq[:, -3:]
        y = y[:, : 4 * n]
        self.n_steps += n
        keep = self.audio.shape[-1] - (hist + n * hop) + 320
        self.audio = self.audio[:, -keep:]
        return y.reshape(y.shape[0], n, 1, -1)

    @torch.no_grad()
    def forward_full(self, w: torch.Tensor) -> torch.Tensor:
        """Whole-conversation pass (the training side's reference): ``w`` [B, S] -> [B, ceil(S / 1280), 1, D]."""
        enc = self.core.enc
        T = -(-w.shape[-1] // SAMPLES_PER_STEP)
        x = F.pad(w, (0, T * SAMPLES_PER_STEP - w.shape[-1]))[:, None]
        z = enc.encoder.gEncoder(x).transpose(1, 2)
        g, _ = enc.encoder.gAR.baseNet(z)
        g = torch.cat([g.new_zeros(g.shape[0], 4, g.shape[-1]), g], 1)
        h = enc.downsample(g)[:, : 4 * T]
        if h.shape[1] < 4 * T:
            h = torch.cat([h, h[:, -1:].expand(-1, 4 * T - h.shape[1], -1)], 1)
        return h.reshape(h.shape[0], T, 1, -1)


MIMI_LAYERS = ("seanet",) + tuple(f"tr{i}" for i in range(1, 9))


class MimiAllCore(nn.Module):
    """Frozen Mimi encoder as a streaming ONNX graph that also returns every layer.

    The graph (``continuous_mimi_alllayers_b2_fp32.onnx`` in ``maai-kyoto/continuous-mimi-onnx``; one 80 ms call =
    1920 samples at 24 kHz for both channels) is the continuous-Mimi streaming export with ``seanet`` and ``tr1`` ..
    ``tr8`` (each ``[2, 2, 512]``, two 25 Hz frames) appended to its outputs. It is downloaded like the other Mimi
    graphs (:func:`maai.util.download_continuous_mimi_onnx`), or read from ``mimi_onnx_fp32_path``. The 16 -> 24 kHz
    resampling uses the sinc kernel of ``torchaudio.functional.resample`` (``assets["mimi_resample_kernel"]``,
    ``[3, 1, 16]``), so that the features equal those of a whole-recording pass.
    """

    layers = MIMI_LAYERS
    out_dim = 1024

    def __init__(self, config: dict, assets: dict, runtime: Optional[dict] = None):
        super().__init__()
        import json
        import os

        import numpy as np

        rt = runtime or runtime_options()
        self._np = np
        self.hf_name = config.get("mimi_hf_model", "kyutai/mimi")
        self._hf = None
        self._rt = rt
        self.register_buffer("kernel", assets["mimi_resample_kernel"].float(), persistent=False)
        if not rt.get("streaming", True):
            self.batch, self.sess = 2, None
            return
        if not rt["use_mimi_onnx"]:
            raise ValueError("v3 models run the Mimi encoder as ONNX in streaming; use_mimi_onnx=False is not supported.")
        if rt["mimi_onnx_precision"] != "fp32":
            raise ValueError("v3 models use the FP32 Mimi graph; set mimi_onnx_precision='fp32'.")
        meta = dict(config["mimi_onnx"])
        if rt.get("mimi_onnx_path"):  # local copy (like mimi_onnx_fp32_path for the Mimi models)
            src = str(rt["mimi_onnx_path"])
            meta_path = rt.get("mimi_onnx_meta_path") or (f"{src}.json" if os.path.isfile(f"{src}.json") else os.path.splitext(src)[0] + ".json")
        elif "mimi_onnx" in assets:  # local exports carry the graph
            src = assets["mimi_onnx"].numpy().tobytes() if isinstance(assets["mimi_onnx"], torch.Tensor) else bytes(assets["mimi_onnx"])
            meta_path = None
        else:
            from ..util import download_continuous_mimi_onnx

            src, meta_path = download_continuous_mimi_onnx(precision="fp32", cache_dir=rt.get("cache_dir"),
                                                           force_download=rt.get("force_download", False), variant="alllayers-b2")
        if meta_path and os.path.isfile(meta_path):
            meta |= {k: v for k, v in json.loads(open(meta_path, encoding="utf-8").read()).items()
                     if k in ("num_pad_tensors", "num_past_tensors", "max_past_len", "pad_template_shapes", "past_template_shapes")}
        self.meta = meta
        self.n_state = int(meta["num_pad_tensors"]) + int(meta["num_past_tensors"])
        self.L = int(meta["max_past_len"])
        self.state_shapes = [tuple(s) for s in meta["pad_template_shapes"] + meta["past_template_shapes"]]
        self.batch = int(self.state_shapes[-1][0])  # 1: one call per channel; 2: both channels in one call
        if isinstance(src, str):
            print(f"Using ONNX Mimi (all layers) for v3: {src}")
        self.sess = _ort_session(src, rt["mimi_threads"], rt["mimi_inter_threads"], rt["allow_spinning"], rt["device"])
        names = [o.name for o in self.sess.get_outputs()]
        if tuple(names[-9:]) != MIMI_LAYERS:
            raise RuntimeError(f"Mimi ONNX outputs do not end with the layers: {names[-9:]}")
        self.in_names = [i.name for i in self.sess.get_inputs()]

    def hf_model(self, device) -> nn.Module:
        """Mimi in PyTorch (``transformers.MimiModel``), loaded on first use (whole-recording inference only)."""
        if self._hf is None:
            from transformers import MimiModel

            m = MimiModel.from_pretrained(self.hf_name).eval()
            for p in m.parameters():
                p.requires_grad_(False)
            # padding_total is a tensor buffer; F.pad needs ints (on GPU the replicate padding fails otherwise)
            for mod in m.modules():
                if hasattr(mod, "_pad1d"):
                    orig = mod._pad1d
                    mod._pad1d = lambda h, pads, mode="constant", value=0.0, orig=orig: orig(
                        h, tuple(int(x) for x in pads), mode=mode, value=value)
            self._hf = (m,)  # not registered: not part of the checkpoint
        m = self._hf[0]
        if next(m.parameters()).device != torch.device(device):
            m.to(device)
        return m

    @torch.no_grad()
    def offline(self, w: torch.Tensor, weights: torch.Tensor, delay: int = 80, conv_chunk: int = 1500,
                conv_left: int = 50, conv_right: int = 8, chunk: int = 250) -> torch.Tensor:
        """Whole recordings ``w`` [M, S] -> [M, S // 1280, 1024], the layers mixed with ``weights``.

        The input gets the stream's delay and is resampled with the same kernel (so the 24 kHz signal is the
        stream's), then Mimi runs in PyTorch as on the training side: SEANet ``conv_chunk`` 25 Hz frames at a time
        with ``conv_left`` / ``conv_right`` frames of margin (its receptive field is under 1 s), the transformer
        ``chunk`` frames at a time with its KV cache (sliding window).
        """
        from transformers import DynamicCache

        W, hop = MimiAllStream.WIDTH, SAMPLES_PER_STEP
        M = w.shape[0]
        T = w.shape[-1] // hop
        x = F.pad(w[:, : T * hop].float(), (W + delay, 0))[:, : T * hop + 2 * W]
        y = F.conv1d(x[:, None], self.kernel.to(x.device), stride=2)  # [M, 3, 640 T]
        x24 = y.transpose(1, 2).reshape(M, 1, T * 1920)
        m = self.hf_model(w.device)
        parts: dict = {}
        hooks = [layer.register_forward_hook(lambda mod, a, o, i=i: parts.setdefault(i, []).append(o[0] if isinstance(o, tuple) else o))
                 for i, layer in enumerate(m.encoder_transformer.layers)]
        try:
            n25 = 2 * T
            embs = []
            for st in range(0, n25, conv_chunk):
                en = min(st + conv_chunk, n25)
                a, b = max(st - conv_left, 0), min(en + conv_right, n25)
                e = m.encoder(x24[..., a * 960 : b * 960])
                embs.append(e[..., st - a : en - a])
            emb = torch.cat(embs, -1).transpose(1, 2)  # [M, 2T, 512]
            cache = DynamicCache(config=m.encoder_transformer.config)
            for st in range(0, n25, chunk):
                m.encoder_transformer(emb[:, st : st + chunk], past_key_values=cache, use_cache=True)
        finally:
            for h in hooks:
                h.remove()
        layers = [emb] + [torch.cat(parts[i], 1) for i in range(len(m.encoder_transformer.layers))]
        acc = None
        for wt, h in zip(weights, layers):
            h = h[:, : 2 * T].reshape(M, T, 1024)
            h = F.layer_norm(h.float(), h.shape[-1:]) * wt
            acc = h if acc is None else acc + h
        return acc


class MimiAllStream(nn.Module):
    """Streaming Mimi features for one channel: ``[B=1, n, 9, 1024]`` per call.

    The input is delayed by ``delay`` samples (default 80 = 5 ms, as in the unified
    test, which covers the 7-sample look-ahead of the sinc resampler), then cut into
    1280-sample steps; each step is resampled to 24 kHz with the previous 7 samples
    and the next 7 samples and passed through the ONNX graph with its caches.
    """

    WIDTH = 7  # sinc kernel half width (16 kHz samples)

    def __init__(self, core: MimiAllCore, padding: int = 320, delay: int = 80):
        super().__init__()
        if delay < self.WIDTH:
            raise ValueError("delay must cover the 7-sample look-ahead of the resampler")
        self._core = (core,)
        self.padding = padding
        self.delay = int(delay)
        self.reset_streaming_state()

    @property
    def core(self) -> MimiAllCore:
        return self._core[0]

    def reset_streaming_state(self):
        c = self.core
        self.audio = None  # delayed signal from the next step's first sample - 7
        self.states = [c._np.zeros(s, c._np.float32) for s in getattr(c, "state_shapes", [])]  # none when loaded for batch only
        self.cpos = 0
        self.pos = 0

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        c, np = self.core, self.core._np
        if x.ndim == 3:
            x = x[:, 0]
        B = c.batch
        if x.shape[0] != B:
            raise ValueError(f"this Mimi graph takes {B} channel(s) per call, got {x.shape[0]}")
        new = x[:, self.padding:].float().cpu()
        if self.audio is None:  # delay + the resampler's zero history
            new = torch.cat([new.new_zeros(B, self.WIDTH + self.delay), new], -1)
        self.audio = new if self.audio is None else torch.cat([self.audio, new], -1)
        W, hop = self.WIDTH, SAMPLES_PER_STEP
        outs = []
        while self.audio.shape[-1] >= W + hop + W:
            seg = self.audio[:, : W + hop + W]
            y = F.conv1d(seg[:, None], c.kernel.cpu(), stride=2)  # [B, 3, 640]
            wave = np.ascontiguousarray(y.transpose(1, 2).reshape(B, 1, 1920).numpy())
            feed = {"wave_24k": wave, "cache_position": (np.arange(2, dtype=np.int64) + self.cpos) % c.L,
                    "position_ids": np.arange(2, dtype=np.int64) + self.pos}
            feed.update(zip(c.in_names[3:], self.states))
            o = c.sess.run(None, feed)
            self.cpos = int(o[1].reshape(-1)[-1])
            self.states = o[2 : 2 + c.n_state]
            self.pos += 2
            outs.append(np.stack([o[-9 + i].reshape(B, 1024) for i in range(9)], 1))  # [B, 9, 1024]; frames 2t, 2t+1 side by side
            self.audio = self.audio[:, hop:]
        if not outs:
            return torch.zeros(B, 0, 9, 1024, device=x.device)
        return torch.from_numpy(np.stack(outs, 1)).to(x.device)  # [B, n, 9, 1024]


class _Module(nn.Module):
    """Plain container so that parameter names follow the training side."""


class NemotronCore(nn.Module):
    """Frozen Nemotron Speech Streaming encoder (cache-aware FastConformer, no look-ahead), every layer.

    Step ``t`` outputs encoder frame ``t + 1``: the subsampling output scaled by ``input_scale`` and the 24 block
    outputs, computed from the audio with 200 zero samples in front, as in training. Encoder frame ``k >= 1``
    comes from log-Mel frames ``8k - 7 .. 8k``.

    Streaming backend: an ONNX graph of one step (8 log-Mel frames -> 1 encoder frame) with the caches in ring
    buffers. Log-Mel frame 0 only sees the 200 leading zeros, so encoder frame 0 and the state after it are
    constants; that state (``nemotron_init_*``) and the relative-position key projections (``nemotron_relk``)
    come with the graphs (released checkpoints: ``maai-kyoto/nemotron-streaming-onnx``, see
    ``config["nemotron"]["files"]``), and every step runs the same graph. ``nemotron_onnx_precision`` picks the graph:
    ``nb8`` (default; the weight matrix products in 8 bit with a scale per block of 32 and int8 products, the
    smallest error among the 8-bit variants tried; about 2x faster than fp32 on CPU), ``fp32``, or ``torch`` for
    the PyTorch implementation below. The caches are bound once with IOBinding and updated in place.
    Whole-recording inference (:meth:`offline`) always runs the PyTorch encoder in float32, with the weights of
    ``config["nemotron"]["model_id"]`` from the Hugging Face Hub.
    """

    def __init__(self, config: dict, assets: dict, runtime: Optional[dict] = None):
        super().__init__()
        rt = runtime or runtime_options()
        self._rt = rt
        c = dict(config["nemotron"])
        self.c = c
        C, H = int(c["hidden_size"]), int(c["num_attention_heads"])
        self.C, self.H, self.d = C, H, C // H
        self.W = int(c["sliding_window"]) - 1
        self.K = int(c["conv_kernel_size"])
        self.input_scale = float(c["input_scale"])
        self.ks, self.st = int(c["subsampling_conv_kernel_size"]), int(c["subsampling_conv_stride"])
        self.layers = tuple(range(int(c["num_hidden_layers"]) + 1))
        self.out_dim = C
        self.register_buffer("mel_filters", assets["nemotron_mel_filters"].float(), persistent=False)  # [n_mels, n_fft // 2 + 1]
        self.register_buffer("window", torch.hann_window(int(c["win_length"]), periodic=False), persistent=False)
        # Streaming: the one-step graph (nb8 by default) on the CPU. Whole-recording inference (offline) always uses
        # the float32 PyTorch encoder.
        self.backend = rt["nemotron_precision"]
        self.sess = None
        self.gpu, self.gpu_device = False, None
        state = self._state(assets)
        if "nemotron_relk" in state:
            self.register_buffer("relk", state["nemotron_relk"].float(), persistent=False)  # [layers, H, W + 1, d], distance W .. 0
        if not rt.get("streaming", True):  # whole-recording inference: the PyTorch encoder, built on first use
            return
        if self.backend == "torch":
            if c.get("torch_weights"):  # the checkpoint carries the weights (loaded with the state dict)
                self._build_torch()
            else:
                self.ensure_torch("cpu")
            return
        path = self._graph_path(self.backend)
        on_gpu = rt["device"].startswith("cuda") and self.backend == "fp32"
        self.sess = _ort_session(str(path), rt["nemotron_threads"], 1, rt["allow_spinning"], rt["device"] if on_gpu else "cpu")
        # GPU: the caches are torch tensors on the GPU, bound to the graph by pointer and updated in place there
        self.gpu = on_gpu and "CUDAExecutionProvider" in self.sess.get_providers()
        self.gpu_device = torch.device(rt["device"]) if self.gpu else None
        print(f"Using ONNX Nemotron ({self.backend}, {'GPU' if self.gpu else 'CPU'}) for v3: {path}")
        self.sess_names = [i.name for i in self.sess.get_inputs()]
        self.init = {k[len("nemotron_init_"):]: v.float().numpy() for k, v in state.items() if k.startswith("nemotron_init_")}

    def _state(self, assets: dict) -> dict:
        """``nemotron_relk`` and ``nemotron_init_*``: from the checkpoint (local exports), ``nemotron_onnx_dir``, or the
        Nemotron ONNX repository (``config["nemotron"]["files"]["state"]``)."""
        import os

        if "nemotron_relk" in assets:
            return dict(assets)
        rt, c = self._rt, self.c
        if rt.get("nemotron_dir"):
            path = os.path.join(rt["nemotron_dir"], "ring_state.pt")
        elif "files" in c:
            path = _hub_download(c["files"]["repo"], c["files"]["state"], rt)
        else:
            raise ValueError("this v3 checkpoint needs nemotron_onnx_dir (no Nemotron state in the checkpoint)")
        st = torch.load(path, map_location="cpu", weights_only=True)
        return {k: v for k, v in st.items() if k == "nemotron_relk" or k.startswith("nemotron_init_")}

    def _graph_path(self, backend: str) -> str:
        """Local path of the one-step graph for ``backend`` (its external weight file is next to it)."""
        import os

        rt, c = self._rt, self.c
        if rt.get("nemotron_dir"):
            return os.path.join(rt["nemotron_dir"], f"ring_{backend}.onnx")
        if "files" in c:
            f = c["files"]
            if backend not in f:
                raise ValueError(f"no Nemotron graph for {backend!r} (available: {[k for k in f if k not in ('repo', 'state')]})")
            path = _hub_download(f["repo"], f[backend], rt)
            _hub_download(f["repo"], f[backend] + ".data", rt)
            return path
        if backend not in ("fp32", "nb8"):
            raise ValueError(f"this checkpoint has no Nemotron {backend!r} graph; use nemotron_onnx_dir or a released checkpoint")
        return c[{"fp32": "onnx", "nb8": "onnx_nb8"}[backend]]  # local exports: absolute paths

    def _build_torch(self):
        import math

        c, C, H = self.c, self.C, self.H
        ks, st, ch = self.ks, self.st, int(c["subsampling_conv_channels"])
        enc, sub = _Module(), _Module()
        sub.conv_in = nn.Conv2d(1, ch, ks, stride=st)
        sub.layers = nn.ModuleList()
        for _ in range(1, int(round(math.log2(int(c["subsampling_factor"]))))):
            lay = _Module()
            lay.depthwise_conv = nn.Conv2d(ch, ch, ks, stride=st, groups=ch)
            lay.pointwise_conv = nn.Conv2d(ch, ch, 1)
            sub.layers.append(lay)
        sub.linear = nn.Linear(int(c["subsampling_out_hidden_size"]), C)
        enc.subsampling = sub
        bias_att, bias_conv = bool(c.get("attention_bias", True)), bool(c.get("convolution_bias", True))
        F_ = int(c["intermediate_size"])
        enc.layers = nn.ModuleList()
        for _ in range(int(c["num_hidden_layers"])):
            b = _Module()
            for nm in ("feed_forward1", "feed_forward2"):
                ff = _Module()
                ff.linear1, ff.linear2 = nn.Linear(C, F_, bias=bias_att), nn.Linear(F_, C, bias=bias_att)
                setattr(b, nm, ff)
            at = _Module()
            at.q_proj, at.k_proj, at.v_proj, at.o_proj = (nn.Linear(C, C, bias=bias_att) for _ in range(4))
            at.bias_u, at.bias_v = nn.Parameter(torch.zeros(H, self.d)), nn.Parameter(torch.zeros(H, self.d))
            b.self_attn = at
            cv = _Module()
            cv.pointwise_conv1 = nn.Conv1d(C, 2 * C, 1, bias=bias_conv)
            cv.depthwise_conv = nn.Conv1d(C, C, self.K, groups=C, bias=bias_conv)
            cv.norm = nn.LayerNorm(C)
            cv.pointwise_conv2 = nn.Conv1d(C, C, 1, bias=bias_conv)
            b.conv = cv
            for nm in ("norm_feed_forward1", "norm_self_att", "norm_conv", "norm_feed_forward2", "norm_out"):
                setattr(b, nm, nn.LayerNorm(C))
            enc.layers.append(b)
        self.enc = enc
        self.act = {"silu": F.silu, "swish": F.silu, "relu": F.relu, "gelu": F.gelu}[c.get("hidden_act", "silu")]

    def ensure_torch(self, device) -> None:
        """Build the PyTorch encoder (whole-recording inference with an ONNX checkpoint): the weights are the
        encoder of ``config["nemotron"]["model_id"]`` on the Hugging Face Hub (the checkpoint keeps only ``relk``)."""
        if getattr(self, "enc", None) is None:
            from huggingface_hub import hf_hub_download
            from safetensors.torch import load_file

            self._build_torch()
            sd = load_file(hf_hub_download(self.c["model_id"], "model.safetensors"))
            sd = {"enc." + k[len("encoder."):]: v for k, v in sd.items() if k.startswith("encoder.")}
            own = set(self.enc.state_dict())
            sd = {k: v for k, v in sd.items() if k[len("enc."):] in own}
            missing = own - {k[len("enc."):] for k in sd}
            if missing:
                raise RuntimeError(f"Nemotron weights missing: {sorted(missing)[:8]}")
            self.enc.load_state_dict({k[len("enc."):]: v for k, v in sd.items()})
            self.enc.eval()
        if not hasattr(self, "relk"):
            raise RuntimeError("the checkpoint has no nemotron_relk")
        self.enc.to(device)
        self.relk = self.relk.to(device)
        self.mel_filters = self.mel_filters.to(device)
        self.window = self.window.to(device)

    def _band_attn(self, i: int, q, k, v, bu, bv, block: int = 256) -> torch.Tensor:
        """Self-attention of layer ``i`` over a whole sequence ([M, L, H, d]): each frame sees itself and the ``W``
        frames before it, with the relative-position term of the stream (``relk``, distance ``W`` .. 0)."""
        M, L, H, d = q.shape
        W = self.W
        relk = self.relk[i]  # [H, W + 1, d]
        out = q.new_empty(M, L, H, d)
        scale = d ** -0.5
        for s in range(0, L, block):
            e = min(s + block, L)
            a0 = max(0, s - W)
            qs = q[:, s:e]
            ac = torch.einsum("mqhd,mkhd->mhqk", qs + bu, k[:, a0:e])
            bd_all = torch.einsum("mqhd,hwd->mhqw", qs + bv, relk)  # [M, H, Q, W + 1]
            dist = torch.arange(s, e, device=q.device)[:, None] - torch.arange(a0, e, device=q.device)[None]
            valid = (dist >= 0) & (dist <= W)
            idx = (W - dist).clamp(0, W)
            bd = torch.gather(bd_all, 3, idx[None, None].expand(M, H, -1, -1))
            sc = ((ac + bd) * scale).masked_fill(~valid, float("-inf"))
            out[:, s:e] = torch.einsum("mhqk,mkhd->mqhd", sc.softmax(-1), v[:, a0:e])
        return out.reshape(M, L, H * d)

    def _subsample(self, mel: torch.Tensor, skip: int, n: int) -> torch.Tensor:
        """Causal subsampling of the log-Mel slice ``mel`` (its first frame is a multiple of the subsampling factor
        or 0) -> encoder frames ``skip .. skip + n - 1`` of the slice, scaled by ``input_scale`` ([M, n, C]). The
        ``skip`` leading frames are a margin (4 frames, beyond the receptive field) so that the zero padding at the
        slice start does not reach the kept frames."""
        ks, st = self.ks, self.st
        sub = self.enc.subsampling
        h = F.relu(sub.conv_in(F.pad(mel[:, None], (ks - 1, st - 1, ks - 1, 0))))
        for lay in sub.layers:
            h = F.relu(lay.pointwise_conv(lay.depthwise_conv(F.pad(h, (ks - 1, st - 1, ks - 1, 0)))))
        h = h.transpose(1, 2)[:, skip : skip + n]
        return sub.linear(h.reshape(h.shape[0], h.shape[1], -1)) * self.input_scale

    @torch.no_grad()
    def offline(self, w: torch.Tensor, weights: torch.Tensor, delay: int = 80, chunk: int = 2000) -> torch.Tensor:
        """Whole recordings ``w`` [M, S] -> [M, S // 1280, C], the 25 layers mixed with ``weights``.

        The same padded signal and log-Mel as :class:`NemotronStream`; the subsampling convolutions are causal in
        time (``ks - 1`` zero frames in front), each block's attention sees the newest ``W + 1`` frames and its
        depthwise convolution ``K - 1`` frames back, as in the stream. Step ``t`` takes encoder frame ``t + 1``.
        """
        self.ensure_torch(w.device)
        c = self.c
        M = w.shape[0]
        T = w.shape[-1] // SAMPLES_PER_STEP
        sf = int(c["subsampling_factor"])
        x = F.pad(w[:, : T * SAMPLES_PER_STEP].float(), (int(c["pre_pad"]) + delay, 0))
        e = torch.cat([x[:, :1], x[:, 1:] - float(c["preemphasis"]) * x[:, :-1]], 1)
        mel = self.mel(e, 0, sf * T + 1, 0)  # [M, frames, n_mels]
        x = torch.cat([self._subsample(mel[:, max(0, sf * (f0 - 4)) : sf * min(f0 + chunk, T + 1) - sf + 1], f0 - max(0, f0 - 4),
                                       min(f0 + chunk, T + 1) - f0) for f0 in range(0, T + 1, chunk)], 1)  # [M, T + 1, C]
        L, C, H, d, K = x.shape[1], self.C, self.H, self.d, self.K
        act = self.act
        acc = F.layer_norm(x, (C,)) * weights[0]
        for i, b in enumerate(self.enc.layers):
            ff = b.feed_forward1
            x = x + 0.5 * ff.linear2(act(ff.linear1(b.norm_feed_forward1(x))))
            a = b.self_attn
            y = b.norm_self_att(x)
            q, k, v = (p(y).view(M, L, H, d) for p in (a.q_proj, a.k_proj, a.v_proj))
            x = x + a.o_proj(self._band_attn(i, q, k, v, a.bias_u, a.bias_v))
            cv = b.conv
            y = F.glu(cv.pointwise_conv1(b.norm_conv(x).transpose(1, 2)), dim=1)  # [M, C, L]
            y = cv.depthwise_conv(F.pad(y, (K - 1, 0)))
            y = act(cv.norm(y.transpose(1, 2)))
            x = x + cv.pointwise_conv2(y.transpose(1, 2)).transpose(1, 2)
            ff = b.feed_forward2
            x = b.norm_out(x + 0.5 * ff.linear2(act(ff.linear1(b.norm_feed_forward2(x)))))
            acc = acc + F.layer_norm(x, (C,)) * weights[i + 1]
        return acc[:, 1 : T + 1]

    # --- log-Mel (same as the feature extractor: pre-emphasis on the 200-sample padded signal, centred STFT
    # with zero padding, power, mel, log(x + 2^-24)); frames are computed only once their samples exist.
    def mel(self, e: torch.Tensor, j0: int, j1: int, e0: int) -> torch.Tensor:
        """Pre-emphasised samples ``e`` (``e[:, i]`` is padded-signal sample ``e0 + i``) -> mel frames ``j0 .. j1 - 1``."""
        c = self.c
        n_fft, hop = int(c["n_fft"]), int(c["hop_length"])
        a, b = j0 * hop - n_fft // 2, (j1 - 1) * hop + n_fft // 2
        seg = e.new_zeros(e.shape[0], b - a)
        lo, hi = max(a, e0), min(b, e0 + e.shape[1])
        if hi > lo:
            seg[:, lo - a : hi - a] = e[:, lo - e0 : hi - e0]
        st = torch.stft(seg, n_fft, hop_length=hop, win_length=int(c["win_length"]), window=self.window, return_complex=True, center=False)
        mag = torch.view_as_real(st)
        power = torch.sqrt(mag.pow(2).sum(-1)).pow(2)
        return torch.log(self.mel_filters @ power + float(c["log_zero_guard"])).transpose(1, 2)  # [B, frames, n_mels]


class NemotronStream(nn.Module):
    """Streaming Nemotron features for a batch of channels: ``[B, n, 25, 1024]`` per call (one per 12.5 Hz step)."""

    def __init__(self, core: NemotronCore, padding: int = 320, delay: int = 0):
        super().__init__()
        self._core = (core,)
        self.padding = padding
        self.delay = int(delay)
        self.reset_streaming_state()

    @property
    def core(self) -> NemotronCore:
        return self._core[0]

    def reset_streaming_state(self):
        self.x = None  # padded signal (pre-pad 200 + delay + audio) from sample self.x0
        self.x0 = 0
        self.prev = None  # last sample before self.x (for pre-emphasis)
        self.n_avail = 0  # padded-signal samples received so far
        self.next_mel = 0
        self.sub_buf = None  # per subsampling conv: input frames not yet consumed
        self.n_steps = 0
        self.kc = None  # per layer: keys / values [B, n, H, d] (newest W)
        self.cc = None  # per layer: depthwise-conv history [B, C, K - 1]
        self.ring = None  # ONNX ring-buffer state after the first step

    def _ring_init(self, B: int):
        """Ring-buffer state after encoder frame 0 (a constant shipped with the checkpoint), for B channels."""
        import numpy as np

        core = self.core
        it = core.init
        rep = lambda a: np.ascontiguousarray(np.repeat(a, B, axis=0))  # noqa: E731
        self.ring = {"s": [rep(it["s0"]), rep(it["s1"]), rep(it["s2"])],
                     "kb": [rep(x) for x in it["kb"]], "vb": [rep(x) for x in it["vb"]], "cb": [rep(x) for x in it["cb"]],
                     "mask": it["mask"].astype(np.float32).copy(), "p": 0, "cp": 0, "Kc": core.K - 1}
        if core.gpu:  # the same state as torch tensors on the GPU
            dev = core.gpu_device
            g = lambda a: torch.from_numpy(np.ascontiguousarray(a)).to(dev)  # noqa: E731
            r = self.ring
            self.ring = {"s": [g(x) for x in r["s"]], "kb": [g(x) for x in r["kb"]], "vb": [g(x) for x in r["vb"]],
                         "cb": [g(x) for x in r["cb"]], "mask": g(r["mask"]), "p": 0, "cp": 0, "Kc": r["Kc"]}

    def _ring_step_gpu(self, mel8: torch.Tensor) -> torch.Tensor:
        """One step on the GPU: every input and output is a torch tensor on the GPU, bound by pointer (IOBinding);
        the new keys / values / convolution inputs are written into the rings there."""
        import numpy as np

        core, r = self.core, self.ring
        dev = core.gpu_device
        W, Kc = core.W, r["Kc"]
        if "io" not in r:
            B, L = r["kb"][0].shape[0], len(r["kb"])
            r["io"] = core.sess.io_binding()
            r["out"] = {"feats": torch.empty(B, L + 1, core.C, device=dev), "s0o": torch.empty_like(r["s"][0]),
                        "s1o": torch.empty_like(r["s"][1]), "s2o": torch.empty_like(r["s"][2]),
                        "knew": torch.empty(L, *r["kb"][0][:, :, 0].shape, device=dev),
                        "vnew": torch.empty(L, *r["vb"][0][:, :, 0].shape, device=dev),
                        "cnew": torch.empty(L, *r["cb"][0][:, :, 0].shape, device=dev)}
            r["ar_w"], r["ar_c"] = torch.arange(W, device=dev), torch.arange(Kc, device=dev)
        io = r["io"]

        def bind(name, t, out=False):
            t = t.contiguous()
            et = np.int64 if t.dtype == torch.int64 else np.float32
            (io.bind_output if out else io.bind_input)(name, "cuda", dev.index or 0, et, list(t.shape), t.data_ptr())
            return t

        keep = [bind("mel", mel8.to(dev, torch.float32)), bind("s0", r["s"][0]), bind("s1", r["s"][1]), bind("s2", r["s"][2]),
                bind("kidx", (r["ar_w"] - r["p"]) % W), bind("cidx", (r["ar_c"] - r["cp"]) % Kc), bind("mask", r["mask"])]
        for n, t in zip(core.sess_names[7:], [*r["kb"], *r["vb"], *r["cb"]]):
            bind(n, t)
        for n, t in r["out"].items():
            bind(n, t, out=True)
        torch.cuda.current_stream(dev).synchronize()
        core.sess.run_with_iobinding(io)
        del keep
        o = r["out"]
        p, cp = r["p"], r["cp"]
        for i in range(len(r["kb"])):
            r["kb"][i][:, :, p] = o["knew"][i]
            r["vb"][i][:, :, p] = o["vnew"][i]
            r["cb"][i][:, :, cp] = o["cnew"][i]
        r["mask"][p] = 1.0
        r["s"] = [o["s0o"].clone(), o["s1o"].clone(), o["s2o"].clone()]
        r["p"], r["cp"] = (p + 1) % W, (cp + 1) % Kc
        return o["feats"].clone()

    def _ring_step(self, mel8: torch.Tensor) -> torch.Tensor:
        """One ONNX step (8 log-Mel frames -> encoder frame). Big caches are bound once (IOBinding) and written in place."""
        import numpy as np
        import onnxruntime as ort

        core, r = self.core, self.ring
        W, Kc = core.W, r["Kc"]
        if "io" not in r:
            io = core.sess.io_binding()
            ov = {}
            big = list(zip(core.sess_names[7:], [*r["kb"], *r["vb"], *r["cb"]])) + [("mask", r["mask"])]
            for n, v in big:
                ov[n] = ort.OrtValue.ortvalue_from_numpy(v)  # shares memory with the numpy arrays
            for n in core.sess_names[:7]:
                if n != "mask":
                    ov[n] = None
            r["io"], r["ov"] = io, ov
            for o in core.sess.get_outputs():
                io.bind_output(o.name, "cpu")
            for n, v in big:
                io.bind_ortvalue_input(n, ov[n])
        io, ov = r["io"], r["ov"]
        small = {"mel": np.ascontiguousarray(mel8.detach().cpu().numpy(), dtype=np.float32), "s0": r["s"][0], "s1": r["s"][1], "s2": r["s"][2],
                 "kidx": ((np.arange(W) - r["p"]) % W).astype(np.int64), "cidx": ((np.arange(Kc) - r["cp"]) % Kc).astype(np.int64)}
        for n, v in small.items():
            io.bind_cpu_input(n, np.ascontiguousarray(v))
        core.sess.run_with_iobinding(io)
        feats, s0, s1, s2, kn, vn, cn = [o.numpy() for o in io.get_outputs()]
        r["s"] = [s0.copy(), s1.copy(), s2.copy()]
        p, cp = r["p"], r["cp"]
        for i in range(len(r["kb"])):
            r["kb"][i][:, :, p] = kn[i]
            r["vb"][i][:, :, p] = vn[i]
            r["cb"][i][:, :, cp] = cn[i]
        r["mask"][p] = 1.0
        r["p"], r["cp"] = (p + 1) % W, (cp + 1) % Kc
        return torch.from_numpy(feats.copy())  # [B, 25, C]

    def _sub_conv(self, i: int, conv: nn.Conv2d, x: torch.Tensor) -> torch.Tensor:
        """Causal strided conv over time (offline: left pad ks - 1, right pad st - 1): output ``m`` sees input ``st m - ks + 1 .. st m``."""
        core = self.core
        ks, st = core.ks, core.st
        x = F.pad(x, (ks - 1, st - 1))  # frequency padding, as the training side
        if self.sub_buf[i] is None:
            self.sub_buf[i] = x.new_zeros(x.shape[0], x.shape[1], ks - 1, x.shape[3])
        buf = torch.cat([self.sub_buf[i], x], 2)
        n = (buf.shape[2] - ks) // st + 1 if buf.shape[2] >= ks else 0
        if n <= 0:
            self.sub_buf[i] = buf
            return buf[:, :, :0]
        y = conv(buf[:, :, : (n - 1) * st + ks])
        self.sub_buf[i] = buf[:, :, n * st :]
        return y

    def _blocks(self, x: torch.Tensor) -> torch.Tensor:
        """x: [B, C] one encoder frame -> [B, 25, C]."""
        core = self.core
        B, H, d, W = x.shape[0], core.H, core.d, core.W
        x = x * core.input_scale
        outs = [x]
        scale = d ** -0.5
        if self.kc is None:
            self.kc = [None] * len(core.enc.layers)
            self.cc = [x.new_zeros(B, core.C, core.K - 1) for _ in core.enc.layers]
        for i, b in enumerate(core.enc.layers):
            ff = b.feed_forward1
            x = x + 0.5 * ff.linear2(core.act(ff.linear1(b.norm_feed_forward1(x))))
            a = b.self_attn
            y = b.norm_self_att(x)
            q, k, v = a.q_proj(y).view(B, H, d), a.k_proj(y).view(B, 1, H, d), a.v_proj(y).view(B, 1, H, d)
            if self.kc[i] is None:
                Kc, Vc = k, v
            else:
                Kc, Vc = torch.cat([self.kc[i][0], k], 1), torch.cat([self.kc[i][1], v], 1)
            L = Kc.shape[1]
            ac = torch.einsum("bhd,blhd->bhl", q + a.bias_u, Kc)
            bd = torch.einsum("bhd,hld->bhl", q + a.bias_v, core.relk[i][:, W + 1 - L :])
            p = ((ac + bd) * scale).softmax(-1)
            o = torch.einsum("bhl,blhd->bhd", p, Vc).reshape(B, -1)
            x = x + a.o_proj(o)
            self.kc[i] = (Kc[:, -W:], Vc[:, -W:])
            cv = b.conv
            y = F.glu(cv.pointwise_conv1(b.norm_conv(x)[:, :, None]), dim=1)  # [B, C, 1]
            win = torch.cat([self.cc[i], y], 2)
            self.cc[i] = win[:, :, 1:]
            y = cv.depthwise_conv(win)[:, :, 0]
            y = core.act(cv.norm(y))
            x = x + cv.pointwise_conv2(y[:, :, None])[:, :, 0]
            ff = b.feed_forward2
            x = b.norm_out(x + 0.5 * ff.linear2(core.act(ff.linear1(b.norm_feed_forward2(x)))))
            outs.append(x)
        return torch.stack(outs, 1)

    @torch.no_grad()
    def forward(self, xin: torch.Tensor) -> torch.Tensor:
        core = self.core
        c = core.c
        hop, n_fft, win = int(c["hop_length"]), int(c["n_fft"]), int(c["win_length"])
        if xin.ndim == 3:
            xin = xin[:, 0]
        new = xin[:, self.padding :].float()
        if self.x is None:
            new = torch.cat([new.new_zeros(new.shape[0], int(c["pre_pad"]) + self.delay), new], 1)
            self.prev = new.new_zeros(new.shape[0], 1)
        # pre-emphasis (the first padded sample is kept as is; it is a zero)
        e_new = torch.cat([new[:, :1] - float(c["preemphasis"]) * self.prev, new[:, 1:] - float(c["preemphasis"]) * new[:, :-1]], 1)
        if self.n_avail == 0:
            e_new[:, 0] = new[:, 0]
        self.prev = new[:, -1:]
        self.x = e_new if self.x is None else torch.cat([self.x, e_new], 1)
        self.n_avail += new.shape[1]
        # mel frame j is final once samples up to j * hop + win / 2 - 1 exist (the window has zero weight beyond)
        j_end = (self.n_avail - win // 2) // hop + 1
        outs = []
        sf = int(c["subsampling_factor"])
        if core.sess is not None:  # ONNX: start from the state after encoder frame 0, then 8 log-Mel frames per step
            if self.ring is None:
                self._ring_init(new.shape[0])
                self.next_mel = 1
            j_end = self.next_mel + max(0, j_end - self.next_mel) // sf * sf
            if j_end > self.next_mel:
                mel = core.mel(self.x, self.next_mel, j_end, self.x0)
                self.next_mel = j_end
                for g in range(mel.shape[1] // sf):
                    step = self._ring_step_gpu if core.gpu else self._ring_step
                    outs.append(step(mel[:, g * sf : (g + 1) * sf]))
        elif j_end > self.next_mel:
            mel = core.mel(self.x, self.next_mel, j_end, self.x0)
            self.next_mel = j_end
            if self.sub_buf is None:
                self.sub_buf = [None] * (1 + len(core.enc.subsampling.layers))
            h = F.relu(self._sub_conv(0, core.enc.subsampling.conv_in, mel[:, None]))
            for i, lay in enumerate(core.enc.subsampling.layers):
                h = F.relu(lay.pointwise_conv(self._sub_conv(i + 1, lay.depthwise_conv, h)))
            h = h.transpose(1, 2)  # [B, n, ch, freq]
            h = core.enc.subsampling.linear(h.reshape(h.shape[0], h.shape[1], -1))  # [B, n, C]
            for f in range(h.shape[1]):
                outs.append(self._blocks(h[:, f]))
            if self.n_steps == 0 and outs:
                outs = outs[1:]  # PyTorch path: frame 0 is computed here; step t uses encoder frame t + 1
        # keep the samples that later mel frames still need
        keep_from = self.next_mel * hop - n_fft // 2 - 1
        if keep_from > self.x0:
            self.x = self.x[:, keep_from - self.x0 :]
            self.x0 = keep_from
        self.n_steps += len(outs)
        if not outs:
            return torch.zeros(xin.shape[0], 0, len(core.layers), core.C, device=xin.device)
        return torch.stack(outs, 1).to(xin.device)


ENCODERS = {"cpc12": (CPC12Core, CPC12Stream), "mimi": (MimiAllCore, MimiAllStream), "nemotron": (NemotronCore, NemotronStream)}
JOINT = ("cpc12", "nemotron")  # streams that take both channels as one batch (Mimi too when its graph has batch 2)


def _is_joint(name: str, core: nn.Module) -> bool:
    return name in JOINT or (name == "mimi" and getattr(core, "batch", 1) == 2)


def _build_core(name: str, config: dict, assets: dict, runtime: Optional[dict] = None) -> nn.Module:
    if name == "cpc12":
        return CPC12Core()
    if name == "mimi":
        return MimiAllCore(config, assets, runtime)
    if name == "nemotron":
        return NemotronCore(config, assets, runtime)
    raise ValueError(f"Unsupported v3 encoder: {name}")


def _build_stream(name: str, core: nn.Module, config: dict) -> nn.Module:
    delay = int(config.get("input_delay_samples", 0))
    if name == "mimi":
        return MimiAllStream(core, delay=delay)
    if name == "nemotron":
        return NemotronStream(core, delay=delay)
    return ENCODERS[name][1](core)


# --------------------------------------------------------------------------- model
def trim_cache(cache: dict, max_frames: int) -> dict:
    """Keep the newest ``max_frames`` steps of every trunk KV cache (same as ``Maai._trim_vap_cache``)."""
    return {key: tuple([t[..., -max_frames:, :] if isinstance(t, torch.Tensor) and t.dim() >= 3 else t for t in lst] for lst in kv)
            for key, kv in cache.items()}


class VapTrunk(nn.Module):
    """The VAP trunk and heads shared by the v3 students and the teacher.

    ``forward`` is the :class:`maai.Maai` step (KV cache), ``forward_batch`` runs whole sequences in chunks with the
    same cache (trimmed to ``window - 1`` past steps, as ``Maai`` does), so both give the same values.
    """

    BINS_P_NOW = [0, 1]
    BINS_PFUTURE = [2, 3]
    is_single_tower = False

    def _init_trunk(self, dim: int, heads: int, ch_layers: int, cross_layers: int, dff_k: int = 3, window: int = 375,
                    cross_norm: bool = True, vap_bins=(0.24, 0.48, 0.72, 0.96)):
        self.frame_hz = FRAME_HZ
        self.sample_rate = 16000
        self.window = int(window)
        self.ar_channel = GPT(dim=dim, dff_k=dff_k, num_layers=int(ch_layers), num_heads=heads, dropout=0.0, context_limit=self.window)
        self.ar = GPTStereoCrossNorm(dim=dim, dff_k=dff_k, num_layers=int(cross_layers), num_heads=heads,
                                     dropout=0.0, context_limit=self.window, cross_norm=bool(cross_norm))
        self.va_classifier = nn.Linear(dim, 1)
        self.vap_head = nn.Linear(dim, 256)
        self.objective = ObjectiveVAP(bin_times=list(vap_bins), frame_hz=FRAME_HZ)

    @property
    def horizon_time(self):
        return self.objective.horizon_time

    def _trunk(self, x1: torch.Tensor, x2: torch.Tensor, cache: dict):
        # Both channels as one batch (same weights): the channel GPT on [x1; x2], and each cross layer with queries
        # [x1; x2] and sources [x2; x1] (both directions use the previous layer's outputs, as GPTStereo does).
        B = x1.shape[0]
        oc = self.ar_channel(torch.cat([x1, x2], 0), past_kv=cache.get("ar"))
        X = oc["x"]
        pk, pv = cache.get("cross", (None, None))
        pkc, pvc = cache.get("cross_c", (None, None))
        nk, nv, nkc, nvc = [], [], [], []
        for i, layer in enumerate(self.ar.layers):
            src = torch.cat([X[B:], X[:B]], 0)
            X, _, _, k, v, kc, vc = _CrossNormLayer.forward(layer, X, src, None, pk[i] if pk else None, pv[i] if pv else None,
                                                             pkc[i] if pkc else None, pvc[i] if pvc else None)
            nk.append(k)
            nv.append(v)
            nkc.append(kc)
            nvc.append(vc)
        out = {"x": self.ar.combinator(X[:B], X[B:]), "x1": X[:B], "x2": X[B:]}
        return out, {"ar": (oc["past_k"], oc["past_v"]), "cross": (nk, nv), "cross_c": (nkc, nvc)}

    def _outputs(self, out: dict) -> dict:
        vad1 = self.va_classifier(out["x1"])
        vad2 = self.va_classifier(out["x2"])
        logits = self.vap_head(out["x"])
        probs = logits.softmax(dim=-1)
        p_bins = self.objective.probs_speaker_bin_aggregate(probs, from_bin=0, to_bin=self.objective.n_bins - 1)
        p_now = self.objective.probs_next_speaker_aggregate(probs, from_bin=self.BINS_P_NOW[0], to_bin=self.BINS_P_NOW[-1])
        p_future = self.objective.probs_next_speaker_aggregate(probs, from_bin=self.BINS_PFUTURE[0], to_bin=self.BINS_PFUTURE[-1])
        return {"logits": logits, "probs": probs, "vad1": vad1, "vad2": vad2, "p_bins": p_bins, "p_now": p_now, "p_future": p_future}

    def _batch_outputs(self, out: dict, logits: bool = False) -> dict:
        """Per-frame tensors with a batch dimension (the keys of ``MaaiBatch`` / ``Maai.get_result``)."""
        o = self._outputs(out)
        pb = o["p_bins"]
        res = {"p_now": o["p_now"], "p_future": o["p_future"], "vad": torch.cat([o["vad1"], o["vad2"]], -1).sigmoid(),
               "p_bins": pb, "p_bins_now": pb[..., 0:2].sum(-1) * 0.5, "p_bins_future": pb[..., 2:4].sum(-1) * 0.5}
        if logits:
            res["logits"] = o["logits"]
        return res

    def forward(self, x1: torch.Tensor, x2: torch.Tensor, cache: Optional[dict] = None, return_all_frames: bool = False):
        out, new_cache = self._trunk(x1, x2, cache or {})
        o = self._outputs(out)
        pb = o["p_bins"]
        p_bins = pb.cpu().tolist()[0]
        p_bins_now = (pb[..., 0:2].sum(-1) * 0.5).cpu().tolist()[0]
        p_bins_future = (pb[..., 2:4].sum(-1) * 0.5).cpu().tolist()[0]
        p_now, p_future = o["p_now"].cpu().tolist()[0], o["p_future"].cpu().tolist()[0]
        v1, v2 = o["vad1"].sigmoid().cpu().tolist()[0], o["vad2"].sigmoid().cpu().tolist()[0]
        frames = [
            {"p_now": p_now[t], "p_future": p_future[t], "vad": [v1[t][0], v2[t][0]], "p_bins": p_bins[t],
             "p_bins_now": p_bins_now[t], "p_bins_future": p_bins_future[t]}
            for t in range(x1.shape[1])
        ]
        return (frames if return_all_frames else frames[-1]), new_cache

    @torch.no_grad()
    def forward_batch(self, x1: torch.Tensor, x2: torch.Tensor, chunk: int = 500, logits: bool = False) -> dict:
        """Trunk and heads over whole sequences ``x1``, ``x2`` [B, T, dim] -> per-frame tensors [B, T, ...].

        Runs ``chunk`` steps per call with the streaming KV cache trimmed to ``window - 1`` steps, so the values are
        those of the frame-by-frame stream (the band mask of every layer reaches back ``window - 1`` steps).
        """
        cache: dict = {}
        parts = []
        for s in range(0, x1.shape[1], chunk):
            out, cache = self._trunk(x1[:, s : s + chunk], x2[:, s : s + chunk], cache)
            parts.append(self._batch_outputs(out, logits))
            cache = trim_cache(cache, self.window - 1)
        if not parts:
            out, _ = self._trunk(x1[:, :1], x2[:, :1], {})
            return {k: v[:, :0] for k, v in self._batch_outputs(out, logits).items()}
        return {k: torch.cat([p[k] for p in parts], 1) for k in parts[0]}


class VapV3(VapTrunk):
    """v3 VAP model with the :class:`maai.Maai` interface (``encode_audio`` / ``forward``) and whole-recording
    inference (:meth:`process_batch`, used by :class:`maai.MaaiBatch`)."""

    def __init__(self, config: dict, assets: Optional[dict] = None, runtime: Optional[dict] = None):
        super().__init__()
        self.config = dict(config)
        assets = assets or {}
        c = self.config
        dim, heads = int(c["dim"]), int(c["heads"])
        self.cores = nn.ModuleDict()
        for k in c["encoders"]:
            self.cores[k] = _build_core(k, c, assets, runtime)
        self.layer_logits = nn.ParameterDict({k: nn.Parameter(torch.zeros(len(e.layers))) for k, e in self.cores.items()})
        self.proj = nn.ModuleDict({k: nn.Linear(e.out_dim, dim) for k, e in self.cores.items()})
        self._init_trunk(dim, heads, int(c["ch_layers"]), int(c["cross_layers"]), c.get("dff_k", 3), int(c.get("window", 375)),
                         bool(c.get("cross_norm", True)), c.get("vap_bins", [0.24, 0.48, 0.72, 0.96]))
        self.load_encoder()

    # maai.Maai calls load_encoder(cpc_model=...) when building other models; here the weights come with the file.
    def load_encoder(self, cpc_model=None):
        # Joint streams (both channels as one batch) live in encoder1 only; maai.Maai resets both groups.
        self.encoder1 = _StreamGroup({k: _build_stream(k, e, self.config) for k, e in self.cores.items()})
        self.encoder2 = _StreamGroup({k: _build_stream(k, e, self.config) for k, e in self.cores.items() if not _is_joint(k, e)})

    def load_v3_state_dict(self, sd: dict, cpc_model: Optional[str] = None):
        """Load the exported weights (training-side names: ``encoders.<name>.*`` -> ``cores.<name>.*``).

        Released checkpoints leave out the frozen CPC (convolutions + LSTM); it is the original LibriLight 60k
        checkpoint, read with :func:`maai.encoder_components.load_CPC` (downloaded to ``cpc_model`` if missing).
        """
        sd = {("cores." + k[len("encoders."):] if k.startswith("encoders.") else k): v for k, v in sd.items()}
        if "cpc12" in self.cores and not any(k.startswith("cores.cpc12.enc.encoder.") for k in sd):
            import os

            from ..encoder_components import load_CPC

            path = cpc_model or os.path.expanduser("~/.cache/cpc/60k_epoch4-d0f474de.pt")
            sd = sd | {"cores.cpc12.enc.encoder." + k: v for k, v in load_CPC(path).state_dict().items()}
        own = self.state_dict()
        sd = {k: v for k, v in sd.items() if k in own or not k.startswith("cores.")}  # drop unused encoder buffers
        missing, unexpected = self.load_state_dict(sd, strict=False)
        # ALiBi slopes and the codebook are fixed (built in __init__)
        missing = [k for k in missing if not k.endswith(".m") and not k.startswith("objective.")]
        if missing or unexpected:
            raise RuntimeError(f"v3 checkpoint mismatch: missing={missing[:8]}, unexpected={unexpected[:8]}")

    def mix(self, hs: dict) -> torch.Tensor:
        x = None
        T = min(h.shape[1] for h in hs.values())
        for k, h in hs.items():
            h = F.layer_norm(h[:, :T].float(), h.shape[-1:])
            h = (h * self.layer_logits[k].softmax(0)[:, None]).sum(-2)
            y = self.proj[k](h)
            x = y if x is None else x + y
        return F.relu(x)

    def encode_audio(self, audio1: torch.Tensor, audio2: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # Encoders in turn (running them in parallel threads was slower on CPU: the ONNX sessions compete for cores).
        # Joint streams (CPC, Nemotron, the batch-2 Mimi graph) take both channels as one batch.
        jobs = []
        for k, core in self.cores.items():
            if _is_joint(k, core):
                jobs.append((k, None, self.encoder1.streams[k], torch.cat([audio1, audio2], 0)))
            else:
                jobs.append((k, 1, self.encoder1.streams[k], audio1))
                jobs.append((k, 2, self.encoder2.streams[k], audio2))
        res = [stream(x) for _, _, stream, x in jobs]
        hs1, hs2 = {}, {}
        for (k, ch, _, _), h in zip(jobs, res):
            if ch is None:
                hs1[k], hs2[k] = h[:1], h[1:]
            elif ch == 1:
                hs1[k] = h
            else:
                hs2[k] = h
        return self.mix(hs1), self.mix(hs2)

    # ------------------------------------------------------------------ whole recordings
    def _delay(self, name: str) -> int:
        return int(self.config.get("input_delay_samples", 0)) if name in ("mimi", "nemotron") else 0

    @torch.no_grad()
    def encode_batch(self, w: torch.Tensor) -> torch.Tensor:
        """Whole recordings ``w`` [M, S] (16 kHz, one row per channel) -> mixed features [M, S // 1280, dim].

        Every encoder runs its whole-sequence PyTorch form (``offline``), which computes the same values as the
        streaming form: CPC (chunked convolutions, LSTM over the whole sequence), Mimi (the same 16 -> 24 kHz
        resampling and input delay as the stream, then Mimi in PyTorch from ``transformers``), Nemotron (the
        same log-Mel and delay, then the encoder in PyTorch with its attention window and causal convolutions).
        """
        x = None
        for k, core in self.cores.items():
            h = core.offline(w, self.layer_logits[k].softmax(0), self._delay(k))  # [M, T, D], layers already mixed
            y = self.proj[k](h)
            x = y if x is None else x + y
        return F.relu(x)

    @torch.no_grad()
    def process_batch(self, w1: torch.Tensor, w2: torch.Tensor, logits: bool = False) -> dict:
        """Whole recordings, two channels ``w1``, ``w2`` [N, S] -> per-step tensors [N, S // 1280, ...]
        (step ``t`` has seen the input up to sample ``1280 (t + 1)``, as in ``Maai``)."""
        N = w1.shape[0]
        with _exact_math():
            x = self.encode_batch(torch.cat([w1, w2], 0).float())
            return self.forward_batch(x[:N], x[N:], logits=logits)

    @torch.no_grad()
    def forward_full(self, audio: torch.Tensor) -> dict:
        """Whole-conversation reference pass (no cache): ``audio`` [2, S] -> logits [1, T, 256] etc.

        Attention is limited to ``window`` steps with the same mask as streaming. Meant for checks
        and offline use on modest lengths (the attention is computed as one T x T matrix).
        """
        hs1 = {k: s.forward_full(audio[0:1]) for k, s in self.encoder1.items()}
        hs2 = {k: s.forward_full(audio[1:2]) for k, s in self.encoder1.items()}
        x1, x2 = self.mix(hs1), self.mix(hs2)
        o1, o2 = self.ar_channel(x1), self.ar_channel(x2)
        return self._outputs(self.ar(o1["x"], o2["x"]))


class _exact_math:
    """Turn off TF32 (convolutions and matmuls) on GPU while a batch runs, so that it matches the fp32 stream."""

    def __enter__(self):
        self.old = (torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32)
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False

    def __exit__(self, *exc):
        torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32 = self.old
        return False


class _StreamGroup(nn.Module):
    """Streams of every encoder for one channel; ``forward`` returns ``{name: [B, n, L, D]}``."""

    def __init__(self, streams: dict):
        super().__init__()
        self.streams = nn.ModuleDict(streams)

    def items(self):
        return self.streams.items()

    def reset_streaming_state(self):
        for s in self.streams.values():
            s.reset_streaming_state()

    def forward(self, x: torch.Tensor) -> dict:
        return {k: s(x) for k, s in self.streams.items()}


def load_v3(obj: dict, device: str = "cpu", cpc_model: Optional[str] = None, conf=None, streaming: bool = True) -> nn.Module:
    """Build a :class:`VapV3`, :class:`maai.models.vap_teacher.VapTeacher`, or
    :class:`maai.models.vap_bc_type.VapBCTypeV3` from a loaded checkpoint dict."""
    if obj.get("format") == "maai_v3_teacher":
        from .vap_teacher import load_teacher

        return load_teacher(obj, device)
    if obj.get("format") == V3_BC_TYPE_FORMAT:
        from .vap_bc_type import VapBCTypeV3

        model = VapBCTypeV3(obj["config"], obj.get("assets"), runtime_options(conf, device, streaming))
        model.load_v3_state_dict(obj["state_dict"], cpc_model=cpc_model)
        if isinstance(obj.get("bc_type_meta"), dict):
            model.bc_type_meta = obj["bc_type_meta"]
        if isinstance(obj.get("bc_encoder_params"), dict):
            model.bc_encoder_params = obj["bc_encoder_params"]
        return model.to(device).eval()
    model = VapV3(obj["config"], obj.get("assets"), runtime_options(conf, device, streaming))
    model.load_v3_state_dict(obj["state_dict"], cpc_model=cpc_model)
    return model.to(device).eval()
