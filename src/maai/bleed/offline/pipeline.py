"""Offline bleed removal for one recorded session (two lapel mics).

    mic A --+
            +- delay estimation -> reference alignment -> linear AEC (PBFDAF) -> residual suppression -> A cleaned
    mic B --+ (reference)
Side B is processed symmetrically with A as the reference.
"""
import json
import os
import time
import warnings

import numpy as np
import soundfile as sf
from scipy.signal import butter, resample_poly, sosfiltfilt

from .._bands import resolve_frame_params
from .aes2 import residual_echo_suppress_v2
from .delay import align_reference, analyze_pair_offline
from .pbfdaf import pbfdaf

DEFAULTS = dict(
    sr=16000,
    hpf_hz=60.0,
    margin=None,         # None: 2 ms at sr (32 @ 16 kHz, 48 @ 24 kHz, 96 @ 48 kHz)
    block=None,          # None: 16 ms at sr (256 @ 16 kHz, 384 @ 24 kHz, 768 @ 48 kHz)
    n_part=20,           # filter length = block * n_part (320 ms)
    mu_max=0.75,
    adapt_mode="far_single",
    dtd_auto=True,       # PHAT-guided gain-invariant bidirectional double-talk calibration
    warmup=True,         # forward-backward pre-adaptation on earliest far-end blocks
    near_hold_ms=300.0,  # freeze adaptation after near-end speech
    dtd_ratio_db=6.0,
    passes=2,
    drift_threshold=0.5,
    aes=True,            # False: linear AEC only (least distortion)
    aes_t60=0.35,
    aes_pow_path=True,   # use the power-domain bleed path model for the residual estimate
    aes_beta=0.7,        # residual suppression strength
    aes_floor_db=-25.0,  # band gain floor during near-end speech
    aes_absent_db=-30.0,  # extra suppression while the near-end talker is silent
    aes_dd_alpha=0.6,    # decision-directed smoothing
    aes_near_thr_db=3.0,  # near-end speech decision threshold
    aes_pre_ms=60.0,     # look-ahead of the near-end speech mask
    aes_post_ms=250.0,   # hangover of the near-end speech mask
    aes_n_bands=48,      # number of ERB bands for the gain
    aes_cng=1.0,         # comfort noise level (0 disables, 1 = input background level)
    aes_refine=1,        # times to re-run AES with the partner's AES output as the reference
    aes_res_cap=True,    # cap the residual estimate at the observed power (prevents over-suppression
                         # of the near-end talker during double talk)
)


def preprocess(x, sr_in, sr, hpf_hz):
    if sr_in != sr:
        g = np.gcd(int(sr_in), int(sr))
        x = resample_poly(x, sr // g, sr_in // g)
    if hpf_hz:
        x = sosfiltfilt(butter(2, hpf_hz, "highpass", fs=sr, output="sos"), x)
    return x


def linear_stage(mic, ref, delay, clock_drift, p, log, far_mask=None):
    """Linear AEC. Returns (pbfdaf result dict, aligned reference)."""
    ref_al = align_reference(ref, len(mic), delay, p["margin"], clock_drift, p["drift_threshold"])
    t0 = time.time()
    res = pbfdaf(mic, ref_al, block=p["block"], n_part=p["n_part"], mu_max=p["mu_max"],
                 dtd_ratio_db=p["dtd_ratio_db"], adapt_mode=p["adapt_mode"],
                 near_hold_ms=p["near_hold_ms"], sr=p["sr"], far_mask=far_mask,
                 warmup=p.get("warmup", True))
    log["aec"] = res["stats"]
    log["aec_sec"] = round(time.time() - t0, 1)
    return res, ref_al


def aes_stage(mic, res, ref_al, p, log, base_learn_mask=None, max_ratio=None, partner_ratio=None):
    """Residual suppression. Returns (output, output without comfort noise, stage learn mask)."""
    if not p["aes"]:
        return res["e"], res["e"], None
    t0 = time.time()
    _, _, nfft = resolve_frame_params(p["sr"], block=p["block"])
    out, st, clean = residual_echo_suppress_v2(
        res["e"], res["y"], mic, ref_al, sr=p["sr"], nfft=nfft, beta=p["aes_beta"], floor_db=p["aes_floor_db"],
        t60=p["aes_t60"], dtd_ratio_db=p["dtd_ratio_db"], near_hold_ms=p["near_hold_ms"],
        use_pow_path=p["aes_pow_path"], dd_alpha=p["aes_dd_alpha"], absent_db=p["aes_absent_db"],
        near_thr_db=p["aes_near_thr_db"], pre_ms=p["aes_pre_ms"], post_ms=p["aes_post_ms"],
        cng=p["aes_cng"], n_bands=p["aes_n_bands"], res_cap=p["aes_res_cap"],
        warmup=p.get("warmup", True), base_learn_mask=base_learn_mask,
        max_ratio=max_ratio, partner_ratio=partner_ratio, return_clean=True)
    learn_mask = st.pop("_learn_mask", None)
    log["aes"] = st
    log["aes_sec"] = round(time.time() - t0, 1)
    return out, clean, learn_mask


def process_pair(a, b, sr_in, **kw):
    """Remove the mutual bleed between two synchronized lapel-mic recordings.

    Args:
        a (np.ndarray): Mono signal of speaker 1's mic.
        b (np.ndarray): Mono signal of speaker 2's mic (same clock / start as ``a``).
        sr_in (int): Sample rate of ``a`` and ``b``.
        **kw: Overrides of :data:`DEFAULTS` (pass ``sr=24000`` / ``sr=48000`` for higher rates,
            or ``sr=None`` to keep ``sr_in``).

    Returns:
        tuple: (a_clean, b_clean, log). The outputs are float32 at ``sr`` (16 kHz by default).
    """
    unknown = set(kw) - set(DEFAULTS)
    if unknown:
        raise TypeError(f"Unknown bleed removal parameter(s): {sorted(unknown)}")
    p = dict(DEFAULTS, **kw)
    sr = int(sr_in) if p["sr"] is None else int(p["sr"])
    block, margin, _ = resolve_frame_params(sr, block=p["block"], margin=p["margin"])
    p["sr"] = sr
    p["block"] = block
    p["margin"] = margin
    a = preprocess(np.asarray(a, np.float64), sr_in, sr, p["hpf_hz"])
    b = preprocess(np.asarray(b, np.float64), sr_in, sr, p["hpf_hz"])
    n = min(len(a), len(b))
    a, b = a[:n], b[:n]

    # Joint peak normalization preserves the physical relative gain between the two microphones;
    # the original scale is restored at the end.
    ga = float(np.max(np.abs(a))) + 1e-12
    gb = float(np.max(np.abs(b))) + 1e-12
    g_joint = max(ga, gb)
    a, b = a / g_joint, b / g_joint

    # Whole-recording PHAT causality, gain-invariant DTD, and delay/drift estimation
    info = analyze_pair_offline(
        a, b, sr, block, dtd_ratio_db=p["dtd_ratio_db"],
        near_hold_ms=p["near_hold_ms"], auto_calibrate=p["dtd_auto"]
    )
    dBA, dAB = info["dBA"], info["dAB"]
    clock_drift = (dBA["drift"] - dAB["drift"]) / 2.0
    log = dict(params=p, n_samples=n, peak_a=ga, peak_b=gb, clock_drift=clock_drift,
               coupling_db=info["coupling_db"],
               delay_b_to_a={k: v for k, v in dBA.items() if k != "block_delays"},
               delay_a_to_b={k: v for k, v in dAB.items() if k != "block_delays"},
               a={}, b={})
    dl_a = (dBA["bulk_delay"], clock_drift)   # delay of the B reference relative to A's mic
    dl_b = (dAB["bulk_delay"], -clock_drift)

    # Linear AEC. From the 2nd pass on, the partner's linear AEC output is the reference (less of our
    # own voice in the reference). The non-linear AES output is not used for the linear filter.
    ref_b, ref_a = b, a
    for it in range(p["passes"]):
        la = log["a"].setdefault(f"pass{it + 1}", {})
        lb = log["b"].setdefault(f"pass{it + 1}", {})
        res_a, ral_a = linear_stage(a, ref_b, *dl_a, p, la, far_mask=info["far_a"])
        res_b, ral_b = linear_stage(b, ref_a, *dl_b, p, lb, far_mask=info["far_b"])
        ref_b, ref_a = res_b["e"].astype(np.float64), res_a["e"].astype(np.float64)

    # Residual suppression
    a_out, a_cl, learn_a = aes_stage(a, res_a, ral_a, p, la,
                                     max_ratio=info["ratio_ba"], partner_ratio=info["ratio_ab"])
    b_out, b_cl, learn_b = aes_stage(b, res_b, ral_b, p, lb,
                                     max_ratio=info["ratio_ab"], partner_ratio=info["ratio_ba"])
    # aes_refine: re-run AES using the partner's AES output (without comfort noise) as the reference,
    # reusing stage-1 learning decisions gated by the cleaned reference power (matching real-time stage 2).
    for it in range(p["aes_refine"]):
        lr_a = log["a"].setdefault(f"refine{it + 1}", {})
        lr_b = log["b"].setdefault(f"refine{it + 1}", {})
        rb = align_reference(b_cl.astype(np.float64), n, dl_a[0], p["margin"], dl_a[1], p["drift_threshold"])
        ra = align_reference(a_cl.astype(np.float64), n, dl_b[0], p["margin"], dl_b[1], p["drift_threshold"])
        a_out, a_cl2, _ = aes_stage(a, res_a, rb, p, lr_a, base_learn_mask=learn_a,
                                    max_ratio=info["ratio_ba"], partner_ratio=info["ratio_ab"])
        b_out, b_cl, _ = aes_stage(b, res_b, ra, p, lr_b, base_learn_mask=learn_b,
                                   max_ratio=info["ratio_ab"], partner_ratio=info["ratio_ba"])
        a_cl = a_cl2

    return (a_out * g_joint).astype(np.float32), (b_out * g_joint).astype(np.float32), log


def _to_int16(x):
    return np.clip(np.round(x * 32767), -32768, 32767).astype(np.int16)


def _read_mono(path):
    x, sr = sf.read(path, dtype="float64")
    if x.ndim > 1:
        x = x[:, 0]
    return x, sr


def process_files(s1=None, s2=None, stereo=None, out_dir=".", prefix=None, **params):
    """Apply offline bleed removal to recorded files and write the results.

    Give either two mono files (``s1``, ``s2``) or one stereo file (``stereo``, L=s1, R=s2).
    Writes ``{prefix}_s1.wav``, ``{prefix}_s2.wav``, ``{prefix}_stereo.wav`` (PCM16 at ``sr``,
    16 kHz by default; supports 16 / 24 / 48 kHz etc. or ``sr=None`` to keep the input rate)
    and ``{prefix}_bleed_log.json`` into ``out_dir``.

    Args:
        s1 (str, optional): Mono WAV of speaker 1's mic.
        s2 (str, optional): Mono WAV of speaker 2's mic.
        stereo (str, optional): Stereo WAV (L = speaker 1, R = speaker 2).
        out_dir (str): Output directory.
        prefix (str, optional): Output file prefix (defaults to the input file name).
        **params: Overrides of :data:`DEFAULTS`.

    Returns:
        dict: Paths of the written files (keys: s1, s2, stereo, log).
    """
    t0 = time.time()
    if stereo is not None:
        x, sr_in = sf.read(stereo, dtype="float64")
        if x.ndim != 2 or x.shape[1] < 2:
            raise ValueError(f"{stereo}: expected a file with at least 2 channels")
        a, b = x[:, 0], x[:, 1]
        src = stereo
    elif s1 is not None and s2 is not None:
        a, sr_in = _read_mono(s1)
        b, sr_b = _read_mono(s2)
        if sr_in != sr_b:
            raise ValueError(f"Sample rate mismatch: {sr_in} vs {sr_b}")
        src = s1
    else:
        raise ValueError("Specify either stereo=... or both s1=... and s2=...")
    if len(a) != len(b):
        warnings.warn(f"Length mismatch {len(a)} vs {len(b)}; truncating to the shorter one")

    a_out, b_out, log = process_pair(a, b, sr_in, **params)
    sr = log["params"]["sr"]

    prefix = prefix or os.path.splitext(os.path.basename(src))[0]
    os.makedirs(out_dir, exist_ok=True)
    paths = {k: os.path.join(out_dir, f"{prefix}_{k}.wav") for k in ("s1", "s2", "stereo")}
    paths["log"] = os.path.join(out_dir, f"{prefix}_bleed_log.json")
    ia, ib = _to_int16(a_out), _to_int16(b_out)
    sf.write(paths["s1"], ia, sr, subtype="PCM_16")
    sf.write(paths["s2"], ib, sr, subtype="PCM_16")
    sf.write(paths["stereo"], np.stack([ia, ib], 1), sr, subtype="PCM_16")
    log.update(input_s1=s1, input_s2=s2, input_stereo=stereo, input_sr=sr_in,
               clipped_samples=int(np.sum(np.abs(a_out) >= 1.0) + np.sum(np.abs(b_out) >= 1.0)),
               elapsed_sec=round(time.time() - t0, 1))
    with open(paths["log"], "w", encoding="utf-8") as f:
        json.dump(log, f, indent=1, ensure_ascii=False, default=float)
    return paths
