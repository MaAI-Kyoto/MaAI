"""Backchannel audio latent encoder and audio-library matcher for MaAI.

Encodes arbitrary backchannel audio clips into the same 48-dimensional
interpretable hybrid latent space (32d speaker-centered Mimi dynamics + 16d
speaker-normalized prosody) predicted by ``Maai(mode="bc_type")``, assigns
human-interpretable clusters (C1..C8), and supports matching predicted
backchannel types / embeddings against a system's own backchannel audio library.

Prosody extraction uses ``praat-parselmouth`` when installed (100% consistent
with training) and falls back cleanly to a pure ``numpy``/``scipy`` acoustic
extractor when ``praat-parselmouth`` is not available.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from math import gcd
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import soundfile as sf
import torch
from scipy.signal import find_peaks, resample_poly

from .util import load_bc_type_encoder_bundle

try:
    import parselmouth as _parselmouth
except ImportError:
    _parselmouth = None


PROSODY_FEATURE_NAMES: List[str] = [
    "f0_mean_st",
    "f0_std_st",
    "f0_range_st",
    "f0_c1_slope",
    "f0_c2_curve",
    "f0_end_minus_start",
    "voiced_ratio",
    "int_mean_rel",
    "int_max_rel",
    "int_std",
    "int_slope",
    "log_dur",
    "num_peaks",
    "peak_rate",
    "hnr_mean",
    "spectral_centroid_rel",
]


def _l2_normalize(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    norm = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.maximum(norm, eps)


def _resample_1d(wav: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    wav = np.asarray(wav, dtype=np.float32)
    if wav.ndim > 1:
        wav = wav.mean(axis=0)
    if int(orig_sr) == int(target_sr):
        return wav
    g = gcd(int(orig_sr), int(target_sr))
    up = int(target_sr) // g
    down = int(orig_sr) // g
    return resample_poly(wav, up, down).astype(np.float32)


def _safe_spectral_centroid(wav: np.ndarray, sr: int) -> float:
    if len(wav) < 64:
        return 1000.0
    n_fft = 512
    hop = 160
    if len(wav) < n_fft:
        pad = np.zeros(n_fft, dtype=np.float32)
        pad[: len(wav)] = wav
        frames = pad[None, :]
    else:
        n_frames = 1 + (len(wav) - n_fft) // hop
        idx = np.arange(n_fft)[None, :] + np.arange(n_frames)[:, None] * hop
        frames = wav[idx]
    win = np.hanning(n_fft).astype(np.float32)
    spec = np.abs(np.fft.rfft(frames * win[None, :], axis=-1)) + 1e-10
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)
    frame_energy = spec.sum(axis=-1)
    thresh = np.percentile(frame_energy, 30)
    mask = frame_energy >= thresh
    if not np.any(mask):
        mask = np.ones_like(frame_energy, dtype=bool)
    centroids = (spec[mask] * freqs[None, :]).sum(axis=-1) / frame_energy[mask]
    return float(np.median(centroids))


def _count_energy_peaks(int_vals: np.ndarray, time_step: float = 0.01) -> int:
    if len(int_vals) < 5:
        return 1
    finite = np.isfinite(int_vals)
    if not np.any(finite):
        return 1
    v = int_vals.copy()
    v[~finite] = np.nanmin(v[finite])
    k = max(3, int(round(0.05 / time_step)))
    kernel = np.ones(k) / k
    smooth = np.convolve(v, kernel, mode="same")
    min_dist = max(2, int(round(0.11 / time_step)))
    peak_floor = np.max(smooth) - 18.0
    peaks, _ = find_peaks(smooth, distance=min_dist, prominence=3.0, height=peak_floor)
    return int(max(1, len(peaks)))


def _extract_raw_acoustic_praat(
    wav: np.ndarray,
    sr: int = 16000,
    f0_floor: float = 65.0,
    f0_ceiling: float = 500.0,
    time_step: float = 0.01,
) -> Dict[str, Any]:
    wav = np.asarray(wav, dtype=np.float64)
    if wav.ndim > 1:
        wav = wav.mean(axis=0)
    dur = len(wav) / float(sr)

    min_samples = int(0.08 * sr)
    if len(wav) < min_samples:
        padded = np.zeros(min_samples, dtype=np.float64)
        padded[: len(wav)] = wav
        snd = _parselmouth.Sound(padded, sampling_frequency=sr)
    else:
        snd = _parselmouth.Sound(wav, sampling_frequency=sr)

    try:
        pitch = snd.to_pitch_ac(time_step=time_step, pitch_floor=f0_floor, pitch_ceiling=f0_ceiling)
        f0 = pitch.selected_array["frequency"].astype(np.float64)
    except Exception:
        f0 = np.zeros(max(1, int(round(dur / time_step))), dtype=np.float64)

    try:
        intensity = snd.to_intensity(minimum_pitch=75.0, time_step=time_step)
        int_vals = intensity.values[0].astype(np.float64)
    except Exception:
        rms = float(np.sqrt(np.mean(wav ** 2) + 1e-12))
        int_vals = np.array([20.0 * np.log10(rms + 1e-12) + 90.0], dtype=np.float64)

    try:
        harm = snd.to_harmonicity_cc(time_step=time_step, minimum_pitch=75.0)
        hnr_vals = harm.values[0].astype(np.float64)
        valid_hnr = hnr_vals[hnr_vals > -100.0]
        hnr_mean = float(np.mean(valid_hnr)) if len(valid_hnr) > 0 else 0.0
    except Exception:
        hnr_mean = 0.0

    spec_cent = _safe_spectral_centroid(wav.astype(np.float32), sr)
    return {
        "dur": dur,
        "f0": f0,
        "int_vals": int_vals,
        "hnr_mean": hnr_mean,
        "spec_cent": spec_cent,
    }


def _extract_raw_acoustic_scipy(
    wav: np.ndarray,
    sr: int = 16000,
    f0_floor: float = 65.0,
    f0_ceiling: float = 500.0,
    time_step: float = 0.01,
) -> Dict[str, Any]:
    """Pure numpy/scipy fallback for F0 (YIN/CMND), intensity (dB), and HNR."""
    wav = np.asarray(wav, dtype=np.float64)
    if wav.ndim > 1:
        wav = wav.mean(axis=0)
    dur = len(wav) / float(sr)

    hop = max(1, int(round(time_step * sr)))
    win_len = max(int(round(0.045 * sr)), int(2.2 * sr / f0_floor))
    if len(wav) < win_len:
        padded = np.zeros(win_len, dtype=np.float64)
        padded[: len(wav)] = wav
    else:
        padded = wav

    n_frames = max(1, 1 + (len(padded) - win_len) // hop)
    lag_min = max(2, int(sr / f0_ceiling))
    lag_max = min(win_len // 2, int(sr / f0_floor))

    f0 = np.zeros(n_frames, dtype=np.float64)
    int_vals = np.zeros(n_frames, dtype=np.float64)
    hnr_list: List[float] = []

    rms_all = np.sqrt(np.mean(padded ** 2) + 1e-12)
    energy_gate = max(1e-5, 0.08 * rms_all)
    hann = np.hanning(win_len)

    for i in range(n_frames):
        frame = padded[i * hop : i * hop + win_len]
        rms = float(np.sqrt(np.mean(frame ** 2) + 1e-12))
        # Calibrated to Praat's ~94 dB SPL reference for unit-amplitude sine
        int_vals[i] = 20.0 * np.log10(rms + 1e-12) + 94.0
        if rms < energy_gate or lag_max <= lag_min:
            continue

        x = frame - np.mean(frame)
        # FFT-based autocorrelation for speed
        n_fft = 1 << int(np.ceil(np.log2(2 * win_len)))
        fx = np.fft.rfft(x * hann, n=n_fft)
        ac = np.fft.irfft(fx * np.conj(fx), n=n_fft)[: lag_max + 1]
        if ac[0] <= 1e-12:
            continue
        r = ac / ac[0]

        # YIN cumulative mean normalized difference approximation via autocorrelation
        diff = np.maximum(0.0, 2.0 * (1.0 - r))
        cmnd = np.ones_like(diff)
        csum = np.cumsum(diff[1:])
        cmnd[1:] = diff[1:] * np.arange(1, len(diff)) / np.maximum(csum, 1e-12)

        sub_cmnd = cmnd[lag_min : lag_max + 1]
        best_rel = int(np.argmin(sub_cmnd))
        best_val = float(sub_cmnd[best_rel])
        best_lag = lag_min + best_rel

        if best_val < 0.35 and r[best_lag] > 0.35:
            # Parabolic interpolation around best_lag
            if 1 <= best_lag < len(cmnd) - 1:
                y0, y1, y2 = cmnd[best_lag - 1], cmnd[best_lag], cmnd[best_lag + 1]
                denom = y0 - 2.0 * y1 + y2
                shift = 0.5 * (y0 - y2) / denom if abs(denom) > 1e-12 else 0.0
                shift = float(np.clip(shift, -0.5, 0.5))
            else:
                shift = 0.0
            f0[i] = sr / float(best_lag + shift)
            r_peak = float(np.clip(r[best_lag], 0.01, 0.999))
            hnr_list.append(10.0 * np.log10(r_peak / (1.0 - r_peak)))

    hnr_mean = float(np.mean(hnr_list)) if hnr_list else 0.0
    spec_cent = _safe_spectral_centroid(wav.astype(np.float32), sr)
    return {
        "dur": dur,
        "f0": f0,
        "int_vals": int_vals,
        "hnr_mean": hnr_mean,
        "spec_cent": spec_cent,
    }


def _prosody_vector_from_stats(
    stats: Dict[str, Any],
    f0_ref: float,
    int_ref: float,
    sc_ref: float,
    time_step: float = 0.01,
) -> np.ndarray:
    dur = max(float(stats["dur"]), 0.05)
    f0 = stats["f0"]
    int_vals = stats["int_vals"]
    hnr_mean = float(stats["hnr_mean"])
    spec_cent = float(stats["spec_cent"])

    voiced_idx = np.where(f0 > 0)[0]
    voiced_ratio = float(len(voiced_idx)) / float(max(1, len(f0)))

    if len(voiced_idx) >= 1:
        st = np.clip(12.0 * np.log2(f0[voiced_idx] / f0_ref), -18.0, 18.0)
        f0_mean_st = float(np.mean(st))
        f0_std_st = float(np.std(st)) if len(st) >= 2 else 0.0
        f0_range_st = (
            float(np.percentile(st, 90) - np.percentile(st, 10))
            if len(st) >= 3
            else 0.0
        )
        if len(f0) > 1:
            u = 2.0 * (voiced_idx.astype(np.float64) / (len(f0) - 1)) - 1.0
        else:
            u = np.zeros_like(st)

        if len(st) >= 4 and (u.max() - u.min()) > 0.15:
            x_leg = np.stack([np.ones_like(u), u, 0.5 * (3.0 * u ** 2 - 1.0)], axis=1)
            reg = np.diag([0.0, 1e-2, 5e-2])
            coef = np.linalg.solve(x_leg.T @ x_leg + reg, x_leg.T @ st)
            f0_c1_slope = float(np.clip(coef[1], -12.0, 12.0))
            f0_c2_curve = float(np.clip(coef[2], -12.0, 12.0))
        elif len(st) >= 2 and (u.max() - u.min()) > 0.1:
            x_lin = np.stack([np.ones_like(u), u], axis=1)
            reg = np.diag([0.0, 1e-2])
            coef = np.linalg.solve(x_lin.T @ x_lin + reg, x_lin.T @ st)
            f0_c1_slope = float(np.clip(coef[1], -12.0, 12.0))
            f0_c2_curve = 0.0
        else:
            f0_c1_slope = 0.0
            f0_c2_curve = 0.0

        if len(st) >= 3:
            k = max(1, len(st) // 3)
            f0_end_minus_start = float(np.clip(np.median(st[-k:]) - np.median(st[:k]), -15.0, 15.0))
        else:
            f0_end_minus_start = 0.0
    else:
        f0_mean_st = f0_std_st = f0_range_st = 0.0
        f0_c1_slope = f0_c2_curve = f0_end_minus_start = 0.0

    finite_int = int_vals[np.isfinite(int_vals)]
    if len(finite_int) >= 1:
        rel_int = np.clip(finite_int - int_ref, -30.0, 30.0)
        int_mean_rel = float(np.mean(rel_int))
        int_max_rel = float(np.percentile(rel_int, 95))
        int_std = float(np.std(rel_int)) if len(rel_int) >= 2 else 0.0
        if len(rel_int) >= 3:
            u_i = np.linspace(-1.0, 1.0, len(rel_int))
            int_slope = float(np.clip(np.dot(u_i, rel_int) / (np.dot(u_i, u_i) + 1e-6), -20.0, 20.0))
        else:
            int_slope = 0.0
    else:
        int_mean_rel = int_max_rel = int_std = int_slope = 0.0

    log_dur = float(np.log(dur))
    num_peaks = float(_count_energy_peaks(int_vals, time_step=time_step))
    peak_rate = float(np.clip(num_peaks / dur, 0.2, 12.0))
    hnr_clamped = float(np.clip(hnr_mean, -5.0, 30.0))
    spec_cent_rel = float(np.clip(np.log((spec_cent + 1e-3) / sc_ref), -2.0, 2.0))

    vec = np.array(
        [
            f0_mean_st,
            f0_std_st,
            f0_range_st,
            f0_c1_slope,
            f0_c2_curve,
            f0_end_minus_start,
            voiced_ratio,
            int_mean_rel,
            int_max_rel,
            int_std,
            int_slope,
            log_dur,
            num_peaks,
            peak_rate,
            hnr_clamped,
            spec_cent_rel,
        ],
        dtype=np.float32,
    )
    return np.nan_to_num(vec, nan=0.0, posinf=0.0, neginf=0.0)


@dataclass
class SpeakerBaseline:
    """Speaker reference statistics for speaker-invariant backchannel encoding."""

    mimi_mean: np.ndarray  # (512,) float32
    f0_median_hz: float
    int_median_db: float
    spec_cent_median_hz: float


class BackchannelEncoder:
    """Encode backchannel audio clips into the 48-d interpretable latent space.

    Uses pretrained ``kyutai/mimi`` (12.5 Hz, 512 d continuous pre-quantizer
    representations) combined with 16-d speaker-normalized prosodic features,
    and projects them with the exact train-fitted PCA / StandardScaler /
    Spherical K-Means parameters bundled with ``mode="bc_type"``.

    Example:
        >>> enc = BackchannelEncoder(lang="jp", device="cpu")
        >>> out = enc.encode_file("un_rising.wav")
        >>> out["embedding"].shape           # (48,)
        >>> out["cluster_id"]                # 0..7
        >>> out["cluster_info"]["label_ja"]  # e.g. "C3: 長め・上昇調↗ (ああ/あー)"
    """

    def __init__(
        self,
        lang: str = "jp",
        *,
        local_model: Optional[str] = None,
        mimi_model_name: str = "kyutai/mimi",
        device: str = "cpu",
        prosody_backend: str = "auto",
        cache_dir: Optional[str] = None,
        force_download: bool = False,
        mimi_model: Optional[Any] = None,
    ):
        """Initialize the BackchannelEncoder.

        Args:
            lang: Language identifier (currently ``'jp'``).
            local_model: Optional path to either ``bc_type_encoder_{lang}.pt``
                or the full ``vap-bc-type_mimi_state_dict_*.pt`` checkpoint.
            mimi_model_name: HuggingFace model ID for pretrained Mimi.
            device: Torch device string (``'cpu'``, ``'cuda'``, ``'cuda:0'``).
            prosody_backend: ``'auto'`` (uses Praat if ``praat-parselmouth`` is
                installed, else pure ``scipy``), ``'praat'``, or ``'scipy'``.
            cache_dir: Optional HuggingFace cache directory.
            force_download: Force re-downloading from HuggingFace Hub.
            mimi_model: Optional already-loaded ``transformers.MimiModel`` to share.
        """
        self.lang = lang
        self.device = torch.device(device)
        self.mimi_model_name = mimi_model_name

        backend = str(prosody_backend).strip().lower()
        if backend == "auto":
            self.prosody_backend = "praat" if _parselmouth is not None else "scipy"
        elif backend == "praat":
            if _parselmouth is None:
                raise ImportError(
                    "prosody_backend='praat' requires praat-parselmouth. "
                    "Install it with `pip install praat-parselmouth` or use prosody_backend='auto'."
                )
            self.prosody_backend = "praat"
        elif backend == "scipy":
            self.prosody_backend = "scipy"
        else:
            raise ValueError(f"Unsupported prosody_backend: {prosody_backend}")

        if local_model is not None:
            bundle = torch.load(local_model, map_location="cpu", weights_only=True)
        else:
            bundle = load_bc_type_encoder_bundle(
                language=lang, cache_dir=cache_dir, force_download=force_download
            )

        if "bc_encoder_params" not in bundle:
            raise ValueError(
                "Loaded file does not contain 'bc_encoder_params'. "
                "Provide bc_type_encoder_jp.pt or vap-bc-type_mimi_state_dict_*.pt."
            )

        params = bundle["bc_encoder_params"]
        self.bc_type_meta: Dict[str, Any] = bundle.get("bc_type_meta", {})

        self.alpha_prosody: float = float(params["alpha_prosody"])
        self.dyn_std_weight: float = float(params["dyn_std_weight"])
        self.dyn_delta_weight: float = float(params["dyn_delta_weight"])
        self.soft_temperature: float = float(params.get("soft_temperature", 0.15))
        self.prosody_feature_names: List[str] = list(
            params.get("prosody_feature_names", PROSODY_FEATURE_NAMES)
        )

        self.mimi_scaler_mean: np.ndarray = self._to_np(params["mimi_scaler_mean"])
        self.mimi_scaler_scale: np.ndarray = self._to_np(params["mimi_scaler_scale"])
        self.mimi_pca_mean: np.ndarray = self._to_np(params["mimi_pca_mean"])
        self.mimi_pca_components: np.ndarray = self._to_np(params["mimi_pca_components"])
        self.prosody_scaler_mean: np.ndarray = self._to_np(params["prosody_scaler_mean"])
        self.prosody_scaler_scale: np.ndarray = self._to_np(params["prosody_scaler_scale"])
        self.centroids: np.ndarray = self._to_np(params["centroids"])
        self.kmeans_centers: np.ndarray = self._to_np(
            params.get("kmeans_centers", params["centroids"])
        )

        dp = params["default_prosody_baseline"]
        self.default_baseline = SpeakerBaseline(
            mimi_mean=self._to_np(params["default_mimi_baseline"]),
            f0_median_hz=float(dp["f0_median_hz"]),
            int_median_db=float(dp["int_median_db"]),
            spec_cent_median_hz=float(dp["spec_cent_median_hz"]),
        )

        self._mimi_model = mimi_model

    @staticmethod
    def _to_np(x: Any) -> np.ndarray:
        if torch.is_tensor(x):
            return x.detach().cpu().numpy().astype(np.float32)
        return np.asarray(x, dtype=np.float32)

    def _ensure_mimi(self):
        if self._mimi_model is None:
            from transformers import MimiModel

            model = MimiModel.from_pretrained(self.mimi_model_name)
            model.eval()
            for p in model.parameters():
                p.requires_grad = False
            model.to(self.device)
            self._mimi_model = model
        return self._mimi_model

    def _extract_raw_acoustic(self, wav_16k: np.ndarray) -> Dict[str, Any]:
        if self.prosody_backend == "praat":
            return _extract_raw_acoustic_praat(wav_16k, sr=16000)
        return _extract_raw_acoustic_scipy(wav_16k, sr=16000)

    @torch.inference_mode()
    def _encode_mimi_stats(
        self,
        segments_16k: List[np.ndarray],
        batch_size: int = 32,
        pre_pad_sec: float = 0.16,
        post_pad_sec: float = 0.08,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Extract Mimi (mean, std, second_half - first_half) for mono 16kHz segments."""
        n = len(segments_16k)
        mimi_mean = np.zeros((n, 512), dtype=np.float32)
        mimi_std = np.zeros((n, 512), dtype=np.float32)
        mimi_delta = np.zeros((n, 512), dtype=np.float32)
        if n == 0:
            return mimi_mean, mimi_std, mimi_delta

        model = self._ensure_mimi()
        mimi_sr = 24000
        hop = 1920  # 24000 / 12.5 Hz
        pre_pad_samples = int(round(pre_pad_sec * mimi_sr))
        post_pad_samples = int(round(post_pad_sec * mimi_sr))
        pre_pad_frames = pre_pad_samples // hop

        for start in range(0, n, batch_size):
            end = min(n, start + batch_size)
            wavs_24k: List[np.ndarray] = []
            n_bc_frames_list: List[int] = []

            for idx in range(start, end):
                w16 = np.asarray(segments_16k[idx], dtype=np.float32)
                if w16.ndim > 1:
                    w16 = w16.mean(axis=0)
                if len(w16) < 160:
                    w16 = np.pad(w16, (0, 160 - len(w16)))
                w24 = _resample_1d(w16, 16000, mimi_sr)
                bc_frames = max(1, int(round(len(w24) / float(hop))))
                n_bc_frames_list.append(bc_frames)
                w_pad = np.pad(w24, (pre_pad_samples, post_pad_samples))
                wavs_24k.append(w_pad)

            max_len = max(len(w) for w in wavs_24k)
            if max_len % hop != 0:
                max_len = ((max_len // hop) + 1) * hop

            batch_np = np.zeros((len(wavs_24k), 1, max_len), dtype=np.float32)
            for bi, w in enumerate(wavs_24k):
                batch_np[bi, 0, : len(w)] = w

            batch_t = torch.from_numpy(batch_np).to(self.device)
            emb = model.encoder(batch_t)
            enc_out = model.encoder_transformer(emb.transpose(1, 2), return_dict=True)
            emb = enc_out.last_hidden_state.transpose(1, 2)
            if getattr(model, "downsample", None) is not None:
                emb = model.downsample(emb)
            emb_np = emb.transpose(1, 2).float().cpu().numpy()  # (B, T, 512)
            t_max = emb_np.shape[1]

            for bi in range(len(wavs_24k)):
                orig_idx = start + bi
                f_start = min(pre_pad_frames, max(0, t_max - 1))
                f_end = min(t_max, f_start + n_bc_frames_list[bi])
                if f_end <= f_start:
                    f_end = min(t_max, f_start + 1)
                seq = emb_np[bi, f_start:f_end, :]
                mimi_mean[orig_idx] = seq.mean(axis=0)
                if seq.shape[0] >= 2:
                    mimi_std[orig_idx] = seq.std(axis=0)
                    mid = seq.shape[0] // 2
                    mimi_delta[orig_idx] = seq[mid:].mean(axis=0) - seq[:mid].mean(axis=0)

        return mimi_mean, mimi_std, mimi_delta

    def project_features(
        self,
        mimi_mean_centered: np.ndarray,
        mimi_std: np.ndarray,
        mimi_delta: np.ndarray,
        prosody_vec: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Project pre-extracted Mimi dynamics & 16d prosody into 48d latent space.

        Returns:
            ``(z_hybrid (N,48), z_mimi (N,32), z_prosody (N,16), cluster_ids (N,), cluster_probs (N,K))``
        """
        m_block = np.concatenate(
            [
                np.asarray(mimi_mean_centered, dtype=np.float32),
                self.dyn_std_weight * np.asarray(mimi_std, dtype=np.float32),
                self.dyn_delta_weight * np.asarray(mimi_delta, dtype=np.float32),
            ],
            axis=-1,
        )
        m_scaled = (m_block - self.mimi_scaler_mean) / self.mimi_scaler_scale
        m_pca = (m_scaled - self.mimi_pca_mean) @ self.mimi_pca_components.T
        z_mimi = _l2_normalize(m_pca)

        p_scaled = np.clip(
            (np.asarray(prosody_vec, dtype=np.float32) - self.prosody_scaler_mean)
            / self.prosody_scaler_scale,
            -4.0,
            4.0,
        )
        z_pros = _l2_normalize(p_scaled)

        a = self.alpha_prosody
        z = _l2_normalize(
            np.concatenate([np.sqrt(1.0 - a) * z_mimi, np.sqrt(a) * z_pros], axis=-1)
        )

        # Hard cluster ID: Euclidean distance to kmeans_centers (100% KMeans parity)
        dists = np.sum((z[:, None, :] - self.kmeans_centers[None, :, :]) ** 2, axis=-1)
        cluster_ids = np.argmin(dists, axis=-1).astype(np.int64)

        # Soft probabilities: cosine softmax to L2-normalized centroids
        sims = (z @ self.centroids.T) / max(self.soft_temperature, 1e-4)
        sims = sims - sims.max(axis=-1, keepdims=True)
        ex = np.exp(sims)
        cluster_probs = (ex / ex.sum(axis=-1, keepdims=True)).astype(np.float32)

        return z, z_mimi, z_pros, cluster_ids, cluster_probs

    def compute_speaker_baseline(
        self,
        speech_segments: Sequence[np.ndarray],
        sr: int = 16000,
        batch_size: int = 32,
    ) -> SpeakerBaseline:
        """Compute speaker-specific Mimi & prosody baselines from general speech."""
        segs_16k = [
            _resample_1d(seg, sr, 16000)
            for seg in speech_segments
            if len(seg) >= int(0.10 * sr)
        ]
        if not segs_16k:
            return self.default_baseline

        m_mean, _, _ = self._encode_mimi_stats(segs_16k, batch_size=batch_size)
        spk_mimi = m_mean.mean(axis=0).astype(np.float32)

        all_f0, all_int, all_sc = [], [], []
        for seg in segs_16k:
            st = self._extract_raw_acoustic(seg)
            voiced = st["f0"][st["f0"] > 0]
            if len(voiced) > 0:
                all_f0.append(voiced)
            iv = st["int_vals"]
            iv = iv[np.isfinite(iv) & (iv > 10.0)]
            if len(iv) > 0:
                all_int.append(iv)
            if st["spec_cent"] > 50.0:
                all_sc.append(st["spec_cent"])

        f0_med = float(np.median(np.concatenate(all_f0))) if all_f0 else self.default_baseline.f0_median_hz
        int_med = float(np.median(np.concatenate(all_int))) if all_int else self.default_baseline.int_median_db
        sc_med = float(np.median(all_sc)) if all_sc else self.default_baseline.spec_cent_median_hz

        return SpeakerBaseline(
            mimi_mean=spk_mimi,
            f0_median_hz=max(65.0, min(450.0, f0_med)),
            int_median_db=int_med,
            spec_cent_median_hz=max(200.0, sc_med),
        )

    def describe_cluster(self, cluster_id: int) -> Dict[str, Any]:
        """Return semantic & prosodic interpretation dict for ``cluster_id`` (0-based)."""
        clusters = self.bc_type_meta.get("clusters", [])
        idx = int(cluster_id)
        if 0 <= idx < len(clusters):
            return dict(clusters[idx])
        return {"id": idx, "id_1based": idx + 1, "code": f"C{idx + 1}", "label_ja": f"C{idx + 1}"}

    def interpret_embedding(
        self,
        embedding: Union[np.ndarray, Sequence[float]],
        *,
        top_k: int = 3,
    ) -> Dict[str, Any]:
        """Map any 48-d latent vector (e.g. predicted ``bc_emb``) to semantic cluster info."""
        z = _l2_normalize(np.asarray(embedding, dtype=np.float32).reshape(1, -1))
        dists = np.sum((z[:, None, :] - self.kmeans_centers[None, :, :]) ** 2, axis=-1)[0]
        cid = int(np.argmin(dists))

        sims = (z @ self.centroids.T)[0]
        logits = (sims - sims.max()) / max(self.soft_temperature, 1e-4)
        probs = np.exp(logits)
        probs = (probs / probs.sum()).astype(np.float32)

        order = np.argsort(-sims)
        k = max(1, min(int(top_k), len(order)))
        top_list = []
        for idx in order[:k]:
            prof = self.describe_cluster(int(idx))
            top_list.append(
                {
                    "id": int(idx),
                    "id_1based": int(idx) + 1,
                    "code": prof.get("code", f"C{int(idx) + 1}"),
                    "cosine_similarity": float(sims[idx]),
                    "probability": float(probs[idx]),
                    "label_ja": prof.get("label_ja", f"C{int(idx) + 1}"),
                    "label_en": prof.get("label_en", f"C{int(idx) + 1}"),
                    "short_name_ja": prof.get("short_name_ja", f"C{int(idx) + 1}"),
                    "pragmatic_role_ja": prof.get("pragmatic_role_ja", ""),
                }
            )
        return {
            "cluster_id": cid,
            "cluster_probs": probs,
            "cluster_info": self.describe_cluster(cid),
            "top_k": top_list,
        }

    def encode_batch(
        self,
        wavs: Sequence[np.ndarray],
        *,
        sr: int = 16000,
        speaker_baseline: Optional[SpeakerBaseline] = None,
        batch_size: int = 32,
    ) -> List[Dict[str, Any]]:
        """Encode a list of backchannel waveforms into 48-d latent embeddings & clusters."""
        if not wavs:
            return []
        base = speaker_baseline if speaker_baseline is not None else self.default_baseline
        segs_16k = [_resample_1d(w, sr, 16000) for w in wavs]

        m_mean, m_std, m_delta = self._encode_mimi_stats(segs_16k, batch_size=batch_size)
        m_centered = m_mean - base.mimi_mean[None, :]

        p_vecs = np.zeros((len(segs_16k), 16), dtype=np.float32)
        for i, seg in enumerate(segs_16k):
            st = self._extract_raw_acoustic(seg)
            p_vecs[i] = _prosody_vector_from_stats(
                st,
                f0_ref=base.f0_median_hz,
                int_ref=base.int_median_db,
                sc_ref=base.spec_cent_median_hz,
            )

        z, z_mimi, z_pros, cids, cprobs = self.project_features(
            m_centered, m_std, m_delta, p_vecs
        )

        outputs: List[Dict[str, Any]] = []
        for i in range(len(segs_16k)):
            cid = int(cids[i])
            outputs.append(
                {
                    "embedding": z[i],
                    "mimi_embedding": z_mimi[i],
                    "prosody_embedding": z_pros[i],
                    "prosody": {
                        name: float(p_vecs[i, j])
                        for j, name in enumerate(self.prosody_feature_names)
                    },
                    "cluster_id": cid,
                    "cluster_id_1based": cid + 1,
                    "cluster_probs": cprobs[i],
                    "cluster_info": self.describe_cluster(cid),
                    "prosody_backend": self.prosody_backend,
                }
            )
        return outputs

    def encode(
        self,
        wav: np.ndarray,
        *,
        sr: int = 16000,
        speaker_baseline: Optional[SpeakerBaseline] = None,
    ) -> Dict[str, Any]:
        """Encode a single backchannel waveform into its 48-d latent representation."""
        return self.encode_batch([wav], sr=sr, speaker_baseline=speaker_baseline)[0]

    def encode_file(
        self,
        wav_path: str,
        *,
        channel: int = 0,
        speaker_baseline: Optional[SpeakerBaseline] = None,
    ) -> Dict[str, Any]:
        """Load a WAV file and encode it into the 48-d backchannel latent space."""
        wav, sr = sf.read(wav_path, dtype="float32", always_2d=True)
        ch = min(int(channel), wav.shape[1] - 1)
        return self.encode(wav[:, ch], sr=int(sr), speaker_baseline=speaker_baseline)


class BackchannelLibrary:
    """Indexed collection of backchannel audio clips in the 48-d latent space.

    Lets a spoken dialogue system or robot pre-encode its own TTS / recorded
    backchannel audio clips and retrieve the best-matching clip in real time
    from ``Maai(mode="bc_type").get_result()``.
    """

    def __init__(self, encoder: Optional[BackchannelEncoder] = None):
        self.encoder = encoder
        self.items: List[Dict[str, Any]] = []
        self._embeddings: Optional[np.ndarray] = None  # (N, 48)
        self._cluster_probs: Optional[np.ndarray] = None  # (N, K)

    def _rebuild_index(self) -> None:
        if not self.items:
            self._embeddings = None
            self._cluster_probs = None
            return
        self._embeddings = _l2_normalize(
            np.stack([it["embedding"] for it in self.items], axis=0)
        )
        self._cluster_probs = np.stack(
            [it["cluster_probs"] for it in self.items], axis=0
        ).astype(np.float32)

    def add_waveform(
        self,
        wav: np.ndarray,
        *,
        sr: int = 16000,
        key: Optional[str] = None,
        path: str = "",
        text: str = "",
        metadata: Optional[Dict[str, Any]] = None,
        speaker_baseline: Optional[SpeakerBaseline] = None,
    ) -> Dict[str, Any]:
        if self.encoder is None:
            raise RuntimeError("BackchannelLibrary requires an encoder to add new audio.")
        enc = self.encoder.encode(wav, sr=sr, speaker_baseline=speaker_baseline)
        entry = {
            "key": key or os.path.basename(path) or f"bc_{len(self.items)}",
            "path": path,
            "text": text,
            "metadata": dict(metadata) if metadata else {},
            "embedding": enc["embedding"],
            "cluster_id": enc["cluster_id"],
            "cluster_probs": enc["cluster_probs"],
            "cluster_info": enc["cluster_info"],
        }
        self.items.append(entry)
        self._rebuild_index()
        return entry

    def add_file(
        self,
        wav_path: str,
        *,
        channel: int = 0,
        key: Optional[str] = None,
        text: str = "",
        metadata: Optional[Dict[str, Any]] = None,
        speaker_baseline: Optional[SpeakerBaseline] = None,
    ) -> Dict[str, Any]:
        wav, sr = sf.read(wav_path, dtype="float32", always_2d=True)
        ch = min(int(channel), wav.shape[1] - 1)
        return self.add_waveform(
            wav[:, ch],
            sr=int(sr),
            key=key or os.path.splitext(os.path.basename(wav_path))[0],
            path=os.path.abspath(wav_path),
            text=text,
            metadata=metadata,
            speaker_baseline=speaker_baseline,
        )

    def add_directory(
        self,
        dir_path: str,
        *,
        ext: str = ".wav",
        speaker_baseline: Optional[SpeakerBaseline] = None,
    ) -> int:
        if self.encoder is None:
            raise RuntimeError("BackchannelLibrary requires an encoder to index a directory.")
        paths = sorted(
            os.path.join(dir_path, fn)
            for fn in os.listdir(dir_path)
            if fn.lower().endswith(ext.lower())
        )
        if not paths:
            return 0
        wavs_16k = []
        for p in paths:
            w, sr = sf.read(p, dtype="float32", always_2d=True)
            wavs_16k.append(_resample_1d(w[:, 0], int(sr), 16000))
        encoded = self.encoder.encode_batch(
            wavs_16k, sr=16000, speaker_baseline=speaker_baseline
        )
        for p, enc in zip(paths, encoded):
            self.items.append(
                {
                    "key": os.path.splitext(os.path.basename(p))[0],
                    "path": os.path.abspath(p),
                    "text": "",
                    "metadata": {},
                    "embedding": enc["embedding"],
                    "cluster_id": enc["cluster_id"],
                    "cluster_probs": enc["cluster_probs"],
                    "cluster_info": enc["cluster_info"],
                }
            )
        self._rebuild_index()
        return len(paths)

    def match(
        self,
        query: Union[Dict[str, Any], np.ndarray, Sequence[float], int],
        *,
        top_k: int = 3,
        alpha_cluster: float = 0.5,
    ) -> List[Dict[str, Any]]:
        """Retrieve the top-k closest backchannel clips from the library.

        Args:
            query: Either a ``Maai(mode="bc_type").get_result()`` dict
                (combines ``bc_emb`` cosine similarity and ``p_bc_type``
                cluster compatibility), a 48-d embedding vector, or an ``int``
                target ``cluster_id`` (0-based).
            top_k: Number of candidates to return.
            alpha_cluster: Blend weight for cluster-probability match when
                ``query`` is a result dict containing both ``bc_emb`` and
                ``p_bc_type`` (``0.0`` = embedding only, ``1.0`` = cluster only).
        """
        if not self.items or self._embeddings is None or self._cluster_probs is None:
            return []

        n = len(self.items)
        if isinstance(query, (int, np.integer)):
            cid = int(query)
            scores = self._cluster_probs[:, cid].astype(np.float32)
        elif isinstance(query, dict):
            has_emb = "bc_emb" in query and query["bc_emb"] is not None
            has_cl = "p_bc_type" in query and query["p_bc_type"] is not None
            if has_emb:
                q_emb = _l2_normalize(np.asarray(query["bc_emb"], dtype=np.float32))
                s_emb = (self._embeddings @ q_emb).astype(np.float32)
            else:
                s_emb = np.zeros(n, dtype=np.float32)
            if has_cl:
                q_cl = np.asarray(query["p_bc_type"], dtype=np.float32)
                # Expected cluster compatibility: sum_k P_pred(k) * P_item(k)
                s_cl = (self._cluster_probs @ q_cl).astype(np.float32)
            else:
                s_cl = np.zeros(n, dtype=np.float32)

            if has_emb and has_cl:
                w = float(np.clip(alpha_cluster, 0.0, 1.0))
                scores = (1.0 - w) * s_emb + w * s_cl
            elif has_emb:
                scores = s_emb
            elif has_cl:
                scores = s_cl
            else:
                raise ValueError("Result dict must contain 'bc_emb' and/or 'p_bc_type'.")
        else:
            q_emb = _l2_normalize(np.asarray(query, dtype=np.float32))
            scores = (self._embeddings @ q_emb).astype(np.float32)

        order = np.argsort(-scores)
        k = max(1, min(int(top_k), n))
        results: List[Dict[str, Any]] = []
        for idx in order[:k]:
            it = self.items[int(idx)]
            results.append(
                {
                    "key": it["key"],
                    "path": it["path"],
                    "text": it["text"],
                    "score": float(scores[idx]),
                    "cluster_id": int(it["cluster_id"]),
                    "cluster_info": it["cluster_info"],
                    "metadata": it["metadata"],
                }
            )
        return results

    def save(self, path: str) -> None:
        """Persist the indexed library (pure tensors + JSON, safe for weights_only=True)."""
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        payload = {
            "format": "maai_bc_library_v1",
            "embeddings": torch.from_numpy(
                self._embeddings if self._embeddings is not None else np.zeros((0, 48), dtype=np.float32)
            ),
            "cluster_probs": torch.from_numpy(
                self._cluster_probs if self._cluster_probs is not None else np.zeros((0, 8), dtype=np.float32)
            ),
            "items_meta": [
                {
                    "key": it["key"],
                    "path": it["path"],
                    "text": it["text"],
                    "cluster_id": int(it["cluster_id"]),
                    "cluster_info": it["cluster_info"],
                    "metadata": it["metadata"],
                }
                for it in self.items
            ],
        }
        torch.save(payload, path)

    @classmethod
    def load(cls, path: str, encoder: Optional[BackchannelEncoder] = None) -> "BackchannelLibrary":
        """Load a pre-indexed library (no Mimi encoder needed for fast runtime lookup)."""
        payload = torch.load(path, map_location="cpu", weights_only=True)
        lib = cls(encoder=encoder)
        embs = payload["embeddings"].numpy().astype(np.float32)
        probs = payload["cluster_probs"].numpy().astype(np.float32)
        for i, meta in enumerate(payload["items_meta"]):
            lib.items.append(
                {
                    "key": meta["key"],
                    "path": meta["path"],
                    "text": meta["text"],
                    "metadata": meta.get("metadata", {}),
                    "embedding": embs[i],
                    "cluster_id": int(meta["cluster_id"]),
                    "cluster_probs": probs[i],
                    "cluster_info": meta.get("cluster_info", {}),
                }
            )
        lib._rebuild_index()
        return lib
