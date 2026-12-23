"""MaAI v3 teacher: a streaming speech LLM (Voxtral Mini 4B Realtime) turned into a two-channel VAP model.

The checkpoint (``format == "maai_v3_teacher"``, written by the training side's export script) holds only what
was trained; the frozen base model is loaded from the Hugging Face Hub (``config["base_model"]``, about 9 GB in
bfloat16; needs ``transformers`` with ``VoxtralRealtimeForConditionalGeneration``)::

    {"format": "maai_v3_teacher", "config": {...}, "state_dict": {...}, "assets": {"mel_filters": ...}}

Architecture (as trained):

* each channel is one stream of the base model: log-Mel (128 bins, 100 Hz) -> causal audio encoder (32 layers,
  50 Hz, sliding window) -> projector (4 frames per 80 ms position) -> decoder (26 layers, LoRA on the
  attention projections, conditioned on the delay ``n_delay``). The decoder's token input is fixed: BOS at
  position 0 and the streaming pad token after it (the model was trained without transcripts).
* the inputs start with ``n_left`` positions (``n_left`` x 80 ms) of silence, as in the base model's streaming
  layout; position ``n_left + t`` is step ``t`` of the recording.
* VAP features per position: the encoder layers (layer-normalised, mixed with ``softmax(enc_logits)``, 4 frames
  side by side) and the decoder layers (likewise with ``dec_logits``), each layer-normalised again and projected,
  summed -> the same trunk and heads as the v3 students (:class:`maai.models.vap_v3.VapTrunk`).

Both channels run as one batch of 2 (the same weights). :meth:`VapTeacher.encode_audio` keeps every cache
between calls (log-Mel samples, the encoder's convolution padding and KV cache, the decoder's KV cache), so
streaming gives the same values as a whole-recording pass (:meth:`VapTeacher.process_batch`), up to bfloat16
rounding. The input is delayed by ``input_delay_samples`` (80 = 5 ms) because the log-Mel window of the last
frame of a step reaches 2.5 ms past the step.

The base model runs on a GPU in practice (one 80 ms step: two streams through 32 + 26 layers).
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .vap_v3 import SAMPLES_PER_STEP, VapTrunk, _exact_math

TEACHER_FORMAT = "maai_v3_teacher"


def is_teacher_checkpoint(obj) -> bool:
    return isinstance(obj, dict) and obj.get("format") == TEACHER_FORMAT


class LoRALinear(nn.Module):
    """``y = W x + (alpha / r) B A x`` with the base ``W`` frozen (same arithmetic as the training side)."""

    def __init__(self, base: nn.Linear, r: int = 16, alpha: float = 32.0):
        super().__init__()
        self.base = base
        self.r = r
        self.scale = alpha / r
        self.lora_a = nn.Parameter(torch.zeros(r, base.in_features, dtype=torch.float32))
        self.lora_b = nn.Parameter(torch.zeros(base.out_features, r, dtype=torch.float32))

    def forward(self, x):
        y = self.base(x)
        z = F.linear(F.linear(x.to(self.lora_a.dtype), self.lora_a), self.lora_b)
        return y + (self.scale * z).to(y.dtype)


def add_lora(module: nn.Module, names=("q_proj", "k_proj", "v_proj", "o_proj"), r: int = 16, alpha: float = 32.0) -> int:
    n = 0
    for parent in list(module.modules()):
        for child_name, child in list(parent.named_children()):
            if child_name in names and isinstance(child, nn.Linear):
                setattr(parent, child_name, LoRALinear(child, r=r, alpha=alpha))
                n += 1
    return n


def _parts(base: nn.Module):
    """(audio encoder, decoder text model, projector, time embedding) of the base model, for both module layouts of
    ``transformers`` (5.5: ``base.audio_tower``, ``base.language_model.model``; later: ``base.model.audio_tower``,
    ``base.model.language_model``)."""
    core = getattr(base, "model", base)
    lm = core.language_model
    text = lm.model if hasattr(lm, "model") and hasattr(lm.model, "layers") else lm
    return core.audio_tower, text, core.multi_modal_projector, core.time_embedding


class _LayerMix:
    """Forward hooks on ``layers`` that accumulate ``sum_l w_l LayerNorm(h_l)`` (fp32, in layer order)."""

    def __init__(self, layers, logits: torch.Tensor):
        self.layers, self.logits = layers, logits

    def __enter__(self):
        self.w = self.logits.softmax(0)
        self.acc = 0
        self.hooks = [layer.register_forward_hook(self._hook(i)) for i, layer in enumerate(self.layers)]
        return self

    def _hook(self, i):
        def hook(_m, _inp, out):
            h = out[0] if isinstance(out, tuple) else out
            self.acc = self.acc + self.w[i] * F.layer_norm(h.float(), h.shape[-1:])

        return hook

    def __exit__(self, *exc):
        for h in self.hooks:
            h.remove()
        return False


class VapTeacher(VapTrunk):
    """Teacher VAP model with the :class:`maai.Maai` interface and whole-recording inference."""

    def __init__(self, config: dict, assets: Optional[dict] = None):
        super().__init__()
        from transformers import VoxtralRealtimeForConditionalGeneration

        self.config = c = dict(config)
        assets = assets or {}
        dtype = getattr(torch, c.get("base_dtype", "bfloat16"))
        base = VoxtralRealtimeForConditionalGeneration.from_pretrained(c["base_model"], dtype=dtype)
        for p in base.parameters():
            p.requires_grad_(False)
        tower, text, _, _ = _parts(base)
        add_lora(text, r=int(c.get("lora_r", 16)), alpha=float(c.get("lora_alpha", 32)))
        self.base = base.eval()
        bc = base.config
        self.enc_logits = nn.Parameter(torch.zeros(len(tower.layers)))
        self.dec_logits = nn.Parameter(torch.zeros(len(text.layers)))
        dim = int(c["dim"])
        self.enc_dim = bc.audio_config.hidden_size * bc.downsample_factor
        self.post_enc = nn.Linear(self.enc_dim, dim)
        self.post_dec = nn.Linear(bc.text_config.hidden_size, dim)
        self._init_trunk(dim, int(c["heads"]), int(c["ch_layers"]), int(c["cross_layers"]), c.get("dff_k", 3), int(c.get("window", 375)),
                         bool(c.get("cross_norm", True)), c.get("vap_bins", [0.24, 0.48, 0.72, 0.96]))
        self.register_buffer("mel_filters", assets["mel_filters"].float(), persistent=False)  # [n_fft // 2 + 1, n_mels]
        self.register_buffer("stft_window", torch.hann_window(int(c["n_fft"])), persistent=False)
        self.n_left, self.n_delay = int(c["n_left"]), int(c["n_delay"])
        self.delay = int(c.get("input_delay_samples", 80))
        self.load_encoder()

    # ------------------------------------------------------------------ Maai interface
    def load_encoder(self, cpc_model=None):
        # Maai resets encoder1 / encoder2 between sessions; the teacher keeps all its state in one object.
        self.encoder1 = _TeacherState(self)
        self.encoder2 = _NoState()

    # LoRA weights are saved under the training side's names (transformers 5.18 layout)
    SAVED_TEXT_PREFIX = "base.model.language_model."

    def load_teacher_state_dict(self, sd: dict):
        text = _parts(self.base)[1]
        prefix = next(n for n, m in self.named_modules() if m is text) + "."
        sd = {(prefix + k[len(self.SAVED_TEXT_PREFIX):] if k.startswith(self.SAVED_TEXT_PREFIX) else k): v for k, v in sd.items()}
        missing, unexpected = self.load_state_dict(sd, strict=False)
        trained = [k for k in missing if not k.startswith("base.") or ".lora_" in k]
        trained = [k for k in trained if not k.endswith(".m") and not k.startswith("objective.")]
        if trained or unexpected:
            raise RuntimeError(f"teacher checkpoint mismatch: missing={trained[:8]}, unexpected={unexpected[:8]}")

    @property
    def device(self):
        return self.post_enc.weight.device

    # ------------------------------------------------------------------ pieces
    def mel(self, x: torch.Tensor, p0: int, p1: int, x0: int = 0) -> torch.Tensor:
        """Log-Mel frames of positions ``p0 .. p1 - 1`` (8 frames each) from the padded signal ``x`` (``x[:, i]`` is
        sample ``x0 + i``), as the base model's feature extractor (centred STFT; frames before the start only see
        the leading silence) -> [B, n_mels, 8 (p1 - p0)]."""
        c = self.config
        n_fft, hop = int(c["n_fft"]), int(c["hop_length"])
        a, b = p0 * 8 * hop - n_fft // 2, (p1 * 8 - 1) * hop + n_fft // 2
        seg = x.new_zeros(x.shape[0], b - a)
        lo, hi = max(a, x0), min(b, x0 + x.shape[1])
        if hi > lo:
            seg[:, lo - a : hi - a] = x[:, lo - x0 : hi - x0]
        st = torch.stft(seg, n_fft, hop, window=self.stft_window, return_complex=True, center=False)
        mel = self.mel_filters.T @ (st.abs() ** 2)
        log_spec = torch.clamp(mel, min=1e-10).log10()
        log_spec = torch.maximum(log_spec, torch.tensor(float(c["global_log_mel_max"]) - 8.0, device=x.device))
        return (log_spec + 4.0) / 4.0

    def _new_state(self, B2: int) -> dict:
        from transformers import DynamicCache
        from transformers.models.voxtral_realtime.modeling_voxtral_realtime import VoxtralRealtimeConv1dPaddingCache

        bc = self.base.config
        return {"enc_cache": DynamicCache(config=bc.audio_config), "pad_cache": VoxtralRealtimeConv1dPaddingCache(),
                "dec_cache": DynamicCache(config=bc.text_config), "n_enc": 0, "pos": 0, "B2": B2}

    def _advance(self, st: dict, mel: torch.Tensor, chunk_pos: int = 375, chunk_dec: int = 250) -> torch.Tensor:
        """Run positions ``st["pos"] ..`` from their log-Mel frames ``mel`` [2B, n_mels, 8 n] -> VAP inputs [2B, n, dim].
        The encoder and the decoder keep their caches in ``st`` (so this works for one position or many)."""
        tower, lm, projector, time_embedding = _parts(self.base)
        dtype = next(tower.parameters()).dtype
        n = mel.shape[-1] // 8
        encs, ads = [], []
        for s in range(0, n, chunk_pos):  # the audio encoder, chunk_pos positions (4 frames each) per call
            e = min(s + chunk_pos, n)
            pos_ids = torch.arange(st["n_enc"], st["n_enc"] + 4 * (e - s), device=mel.device)[None]
            with _LayerMix(tower.layers, self.enc_logits) as mx:
                out = tower(input_features=mel[..., 8 * s : 8 * e].to(dtype), position_ids=pos_ids, past_key_values=st["enc_cache"],
                            padding_cache=st["pad_cache"], use_cache=True)
            st["n_enc"] += 4 * (e - s)
            last = out.last_hidden_state
            ads.append(projector(last.reshape(last.shape[0], -1, self.enc_dim)))
            encs.append(mx.acc.reshape(mx.acc.shape[0], -1, self.enc_dim))
        ad, enc = torch.cat(ads, 1), torch.cat(encs, 1)
        emb = lm.embed_tokens
        c = self.config
        xs = []
        for s in range(0, n, chunk_dec):  # the decoder, chunk_dec positions per call
            e = min(s + chunk_dec, n)
            p0 = st["pos"]
            tok = torch.full((ad.shape[0], e - s), int(c["pad_id"]), dtype=torch.long, device=ad.device)
            if p0 == 0:
                tok[:, 0] = int(c["bos_id"])
            x = ad[:, s:e] + emb(tok)
            tc = time_embedding(torch.full((1,), self.n_delay, device=x.device, dtype=x.dtype))[None]
            pos_ids = torch.arange(p0, p0 + e - s, device=x.device)[None]
            with _LayerMix(lm.layers, self.dec_logits) as mx:
                lm(inputs_embeds=x, t_cond=tc, position_ids=pos_ids, past_key_values=st["dec_cache"], use_cache=True)
            st["pos"] += e - s
            dec = mx.acc
            en = enc[:, s:e]
            xs.append(self.post_enc(F.layer_norm(en, en.shape[-1:])) + self.post_dec(F.layer_norm(dec, dec.shape[-1:])))
        return torch.cat(xs, 1)

    # ------------------------------------------------------------------ streaming
    def encode_audio(self, audio1: torch.Tensor, audio2: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        x = self.encoder1(torch.cat([audio1, audio2], 0))
        return x[:1], x[1:]

    # ------------------------------------------------------------------ whole recordings
    @torch.no_grad()
    def encode_batch(self, w: torch.Tensor) -> torch.Tensor:
        """Whole recordings ``w`` [M, S] (one row per channel) -> VAP inputs [M, n_left + S // 1280, dim], from the
        first of the ``n_left`` leading silent positions (step ``t`` is position ``n_left + t``)."""
        T = w.shape[-1] // SAMPLES_PER_STEP
        x = F.pad(w[:, : T * SAMPLES_PER_STEP].float(), (self.n_left * SAMPLES_PER_STEP + self.delay, 0))
        n_pos = self.n_left + T
        st = self._new_state(w.shape[0])
        out = []
        for p0 in range(0, n_pos, 1500):  # log-Mel 1500 positions (2 min) at a time
            p1 = min(p0 + 1500, n_pos)
            out.append(self._advance(st, self.mel(x, p0, p1)))
        return torch.cat(out, 1)

    @torch.no_grad()
    def process_batch(self, w1: torch.Tensor, w2: torch.Tensor, logits: bool = False) -> dict:
        """Whole recordings, two channels ``w1``, ``w2`` [N, S] -> per-step tensors [N, S // 1280, ...]."""
        N = w1.shape[0]
        with _exact_math():
            x = self.encode_batch(torch.cat([w1, w2], 0).to(self.device))
            out = self.forward_batch(x[:N], x[N:], logits=logits)  # the silent positions go through the trunk, as in the stream
        return {k: v[:, self.n_left :] for k, v in out.items()}


class _NoState(nn.Module):
    def reset_streaming_state(self):
        pass


class _TeacherState(nn.Module):
    """Streaming state of :class:`VapTeacher` for both channels (``forward`` takes [2, 1, padding + new samples])."""

    def __init__(self, model: VapTeacher, padding: int = 320):
        super().__init__()
        self._model = (model,)
        self.padding = padding
        self.reset_streaming_state()

    def reset_streaming_state(self):
        self.st = None
        self.x = None  # padded signal from sample self.x0
        self.x0 = 0
        self.n_avail = 0

    @torch.no_grad()
    def forward(self, xin: torch.Tensor) -> torch.Tensor:
        m = self._model[0]
        if xin.ndim == 3:
            xin = xin[:, 0]
        new = xin[:, self.padding :].float().to(m.device)
        if self.st is None:
            self.st = m._new_state(new.shape[0])
            new = torch.cat([new.new_zeros(new.shape[0], m.n_left * SAMPLES_PER_STEP + m.delay), new], 1)
        self.x = new if self.x is None else torch.cat([self.x, new], 1)
        self.n_avail += new.shape[1]
        c = m.config
        n_fft, hop = int(c["n_fft"]), int(c["hop_length"])
        # position p needs log-Mel frames 8p .. 8p + 7, i.e. samples up to 8 hop (p + 1) - hop + n_fft / 2 - 1
        p_end = (self.n_avail - n_fft // 2 + hop) // (8 * hop)
        p0 = self.st["pos"]
        if p_end <= p0:
            return torch.zeros(new.shape[0], 0, m.post_enc.out_features, device=m.device)
        with _exact_math():
            out = m._advance(self.st, m.mel(self.x, p0, p_end, self.x0))
        keep_from = p_end * 8 * hop - n_fft // 2
        if keep_from > self.x0:
            self.x = self.x[:, keep_from - self.x0 :]
            self.x0 = keep_from
        return out


def load_teacher(obj: dict, device: str = "cpu") -> VapTeacher:
    model = VapTeacher(obj["config"], obj.get("assets"))
    model.load_teacher_state_dict(obj["state_dict"])
    return model.to(device).eval()
