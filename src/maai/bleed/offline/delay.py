"""Delay estimation, fractional reference alignment, and whole-file bidirectional DTD (offline)."""
import numpy as np
from scipy.signal import fftconvolve

from .._bands import resolve_frame_params

rfft, irfft = np.fft.rfft, np.fft.irfft


def gcc_phat_block(mic, ref, max_lag, sr, frame=None, ratio_db=6.0):
    """Estimate the delay [samples] of ``ref`` bleeding into ``mic`` (positive: ref leads).

    The cross spectrum is averaged only over frames where ``ref`` dominates ``mic`` (far-end only)
    to suppress the influence of the opposite-direction bleed.

    Returns:
        tuple: (delay, peak_strength), or (None, 0) if there are no usable frames.
    """
    if frame is None:
        _, _, frame = resolve_frame_params(sr)
    n = min(len(mic), len(ref)) // frame
    if n < 4:
        return None, 0.0
    hop = frame // 2
    nfft = 2 * frame
    while nfft <= 2 * max_lag:
        nfft *= 2
    win = np.hanning(frame)
    starts = np.arange(0, n * frame - frame, hop)
    em = np.array([np.mean(mic[s:s + frame] ** 2) for s in starts])
    er = np.array([np.mean(ref[s:s + frame] ** 2) for s in starts])
    floor = np.percentile(er, 30) + 1e-12
    sel = (er > 10 ** (ratio_db / 10) * em) & (er > 4 * floor)
    if sel.sum() < 4:
        # Fallback for gain-asymmetric / strong-bleed recordings: top quartile of er/em on active frames
        active = er > 4 * floor
        if active.sum() < 4:
            return None, 0.0
        ratio = er / (em + 1e-20)
        thr = np.percentile(ratio[active], 70)
        sel = active & (ratio >= thr)
        if sel.sum() < 4:
            return None, 0.0
    S = np.zeros(nfft // 2 + 1, dtype=np.complex128)
    for s in starts[sel]:
        M = rfft(mic[s:s + frame] * win, nfft)
        R = rfft(ref[s:s + frame] * win, nfft)
        S += M * np.conj(R)
    S /= np.abs(S) + 1e-12
    cc = irfft(S, nfft)
    cc = np.concatenate([cc[-max_lag:], cc[: max_lag + 1]])
    k = int(np.argmax(cc))
    if 0 < k < len(cc) - 1:
        a, b, c = cc[k - 1], cc[k], cc[k + 1]
        den = a - 2 * b + c
        frac = 0.5 * (a - c) / den if den != 0 else 0.0
    else:
        frac = 0.0
    return k - max_lag + frac, float(cc[k])


def estimate_delay(mic, ref, sr, block_sec=4.0, max_lag_ms=30.0, ratio_db=6.0):
    """Estimate per-window delays and return the bulk delay and drift (samples/sample)."""
    n_tot = min(len(mic), len(ref))
    blk = min(int(block_sec * sr), n_tot)
    hop = max(1, blk // 2)
    max_lag = int(max_lag_ms * 1e-3 * sr)
    centers, delays, strengths = [], [], []
    if blk > 0:
        for s in range(0, max(1, n_tot - blk + 1), hop):
            end = min(n_tot, s + blk)
            d, st = gcc_phat_block(mic[s:end], ref[s:end], max_lag, sr, ratio_db=ratio_db)
            if d is not None:
                centers.append((s + end) / 2.0)
                delays.append(d)
                strengths.append(st)
    if len(delays) == 0 and n_tot > 0:
        d, st = gcc_phat_block(mic[:n_tot], ref[:n_tot], max_lag, sr, ratio_db=ratio_db)
        if d is not None:
            centers, delays, strengths = [n_tot / 2.0], [d], [st]
    centers, delays, strengths = map(np.asarray, (centers, delays, strengths))
    if len(delays) == 0:
        return {"bulk_delay": 0.0, "drift": 0.0, "n_blocks": 0, "block_delays": []}
    good = strengths >= np.median(strengths) * 0.5
    med = float(np.median(delays[good]))
    inl = good & (np.abs(delays - med) < 0.5e-3 * sr)
    drift, intercept = 0.0, med
    if inl.sum() >= 4:
        drift, intercept = np.polyfit(centers[inl], delays[inl], 1)
    return {
        "bulk_delay": med,
        "drift": float(drift),
        "intercept": float(intercept),
        "n_blocks": int(len(delays)),
        "n_inliers": int(inl.sum()),
        "block_delays": [(float(c), float(d), float(s)) for c, d, s in zip(centers, delays, strengths)],
    }


def analyze_pair_offline(a, b, sr, block, max_lag_ms=30.0, dtd_ratio_db=6.0, near_hold_ms=300.0,
                         auto_calibrate=True):
    """Vectorized whole-recording PHAT causality, delay/drift, and gain-invariant DTD analysis."""
    L = min(len(a), len(b))
    N = block
    nblk = int(np.ceil(L / N))
    pad = nblk * N - L
    a_pad = np.concatenate([np.zeros(N), a[:L], np.zeros(pad)])
    b_pad = np.concatenate([np.zeros(N), b[:L], np.zeros(pad)])

    idx = np.arange(nblk)[:, None] * N + np.arange(2 * N)[None, :]
    fa_frames = a_pad[idx]
    fb_frames = b_pad[idx]

    ea_blk = np.sum(fa_frames[:, N:] ** 2, axis=1)
    eb_blk = np.sum(fb_frames[:, N:] ** 2, axis=1)
    fa_pow = np.sum(fa_frames ** 2, axis=1)
    fb_pow = np.sum(fb_frames ** 2, axis=1)

    max_lag = int(max_lag_ms * 1e-3 * sr)
    min_sep = max(1, int(round(0.35e-3 * sr)))
    nfft = 4 * N
    while nfft <= 2 * max_lag:
        nfft *= 2
    win = np.hanning(2 * N)[None, :]

    MA = rfft(fa_frames * win, nfft, axis=1)
    MB = rfft(fb_frames * win, nfft, axis=1)
    C = MA * np.conj(MB)
    P = C / (np.abs(C) + 1e-20)
    # 3-frame moving average on normalized PHAT cross-spectrum suppresses diffuse reverb variance
    P_sm = P.copy()
    if nblk >= 3:
        P_sm[1:-1] = (P[:-2] + 2.0 * P[1:-1] + P[2:]) * 0.25
    cc = irfft(P_sm, nfft, axis=1)

    sqrt_nfft = float(np.sqrt(nfft))
    z_pos = np.max(cc[:, min_sep:max_lag + 1], axis=1) * sqrt_nfft
    z_neg = (np.max(cc[:, -max_lag:-min_sep + 1], axis=1) if min_sep > 1 else np.max(cc[:, -max_lag:], axis=1)) * sqrt_nfft

    noise_floor = 1e-10 * (2 * N)
    active = np.maximum(fa_pow, fb_pow) > noise_floor
    L_ab = 10.0 * np.log10((fa_pow + 1e-20) / (fb_pow + 1e-20))

    if auto_calibrate:
        eb_med = np.median(fb_pow[active]) if np.any(active) else 0.0
        ea_med = np.median(fa_pow[active]) if np.any(active) else 0.0

        b_dom = active & (z_pos > 4.0) & (z_pos > 2.0 * np.maximum(z_neg, 1.0)) & (fb_pow > 0.35 * eb_med)
        a_dom = active & (z_neg > 4.0) & (z_neg > 2.0 * np.maximum(z_pos, 1.0)) & (fa_pow > 0.35 * ea_med)
        b_dom2 = b_dom & np.concatenate([[False], b_dom[:-1]])
        a_dom2 = a_dom & np.concatenate([[False], a_dom[:-1]])

        has_b = int(np.sum(b_dom2)) >= 6
        has_a = int(np.sum(a_dom2)) >= 6
        mu_b = float(np.median(L_ab[b_dom2])) if has_b else -float(dtd_ratio_db)
        mu_a = float(np.median(L_ab[a_dom2])) if has_a else +float(dtd_ratio_db)
        if mu_a - mu_b < 5.0:
            mid0 = 0.5 * (mu_a + mu_b)
            mu_b, mu_a = mid0 - 2.5, mid0 + 2.5

        if has_a and has_b:
            M = 0.5 * (mu_a + mu_b)
            S = max(0.5 * (mu_a - mu_b), 2.5)
            delta_far = float(np.clip(0.70 * S, 2.0, float(dtd_ratio_db) + 1.0))
            delta_hold = float(np.clip(0.58 * S, 1.8, float(dtd_ratio_db)))
            thr_b_db = M - delta_far
            thr_a_db = M + delta_far
        else:
            M = 0.0
            delta_hold = float(dtd_ratio_db)
            thr_b_db = max(-float(dtd_ratio_db), mu_b + 2.2) if has_b else -float(dtd_ratio_db)
            thr_a_db = min(+float(dtd_ratio_db), mu_a - 2.2) if has_a else +float(dtd_ratio_db)
            thr_b_db = min(thr_b_db, thr_a_db - 3.5)
        phat_ok_b = (z_pos >= 1.2 * np.maximum(z_neg, 0.0)) | (np.maximum(z_pos, z_neg) < 2.8)
        phat_ok_a = (z_neg >= 1.2 * np.maximum(z_pos, 0.0)) | (np.maximum(z_pos, z_neg) < 2.8)
    else:
        mu_b, mu_a = -float(dtd_ratio_db), +float(dtd_ratio_db)
        M = 0.0
        delta_hold = float(dtd_ratio_db)
        thr_b_db, thr_a_db = mu_b, mu_a
        phat_ok_b = np.ones(nblk, dtype=bool)
        phat_ok_a = np.ones(nblk, dtype=bool)

    L_blk = 10.0 * np.log10((ea_blk + 1e-20) / (eb_blk + 1e-20))
    near_a_raw = active & (L_blk > M + delta_hold)
    near_b_raw = active & (L_blk < M - delta_hold)

    hold_blocks = int(near_hold_ms * 1e-3 * sr / N)
    pre_blocks = 2

    def dilate(raw):
        idx_on = np.flatnonzero(raw)
        if len(idx_on) == 0:
            return np.zeros(nblk, dtype=bool)
        d = np.zeros(nblk + 1, dtype=np.int32)
        np.add.at(d, np.maximum(idx_on - pre_blocks, 0), 1)
        np.add.at(d, np.minimum(idx_on + hold_blocks + 1, nblk), -1)
        return np.cumsum(d)[:nblk] > 0

    hold_a = dilate(near_a_raw)
    hold_b = dilate(near_b_raw)

    far_for_a = active & (eb_blk > 0.25 * noise_floor) & (L_blk < thr_b_db) & phat_ok_b & (~hold_a)
    far_for_b = active & (ea_blk > 0.25 * noise_floor) & (L_blk > thr_a_db) & phat_ok_a & (~hold_b)

    def est_delay_dir(C_dir, mask):
        win_blks = max(8, int(round(4.0 * sr / N)))
        hop_blks = max(4, win_blks // 2)
        centers, delays, strengths = [], [], []

        def peak_from_S(S_acc):
            P_s = S_acc / (np.abs(S_acc) + 1e-20)
            c_s = irfft(P_s, nfft)
            c_s = np.concatenate([c_s[-max_lag:], c_s[:max_lag + 1]])
            k = int(np.argmax(c_s))
            frac = 0.0
            if 0 < k < len(c_s) - 1:
                y0, y1, y2 = c_s[k - 1], c_s[k], c_s[k + 1]
                den = y0 - 2 * y1 + y2
                frac = 0.5 * (y0 - y2) / den if den != 0 else 0.0
            return k - max_lag + frac, float(c_s[k])

        for b0 in range(0, max(1, nblk - win_blks + 1), hop_blks):
            end_b = min(nblk, b0 + win_blks)
            m_sub = mask[b0:end_b]
            if np.sum(m_sub) >= 4:
                S_acc = C_dir[b0:end_b][m_sub].sum(0)
                d, st = peak_from_S(S_acc)
                centers.append(((b0 + end_b) / 2.0) * N)
                delays.append(d)
                strengths.append(st)

        if len(delays) == 0 and np.sum(mask) >= 2:
            d, st = peak_from_S(C_dir[mask].sum(0))
            return dict(bulk_delay=float(d), drift=0.0, intercept=float(d),
                        n_blocks=1, n_inliers=1, block_delays=[])
        if len(delays) == 0:
            return dict(bulk_delay=0.0, drift=0.0, intercept=0.0,
                        n_blocks=0, n_inliers=0, block_delays=[])

        centers, delays, strengths = map(np.asarray, (centers, delays, strengths))
        good = strengths >= np.median(strengths) * 0.5
        med = float(np.median(delays[good]))
        inl = good & (np.abs(delays - med) < 0.5e-3 * sr)
        drift, intercept = 0.0, med
        if np.sum(inl) >= 4:
            drift, intercept = np.polyfit(centers[inl], delays[inl], 1)
        return dict(
            bulk_delay=med, drift=float(drift), intercept=float(intercept),
            n_blocks=int(len(delays)), n_inliers=int(np.sum(inl)),
            block_delays=[(float(c), float(d), float(s)) for c, d, s in zip(centers, delays, strengths)],
        )

    return dict(
        far_a=far_for_a, far_b=far_for_b,
        ratio_ba=10.0 ** (thr_b_db / 10.0), ratio_ab=10.0 ** (-thr_a_db / 10.0),
        dBA=est_delay_dir(C, far_for_a), dAB=est_delay_dir(np.conj(C), far_for_b),
        coupling_db=[mu_b, mu_a],
    )


def align_reference(ref, length, delay, margin, drift=0.0, drift_threshold=0.5):
    """Shift the reference with fractional-sample accuracy so that it leads the mic by ``margin`` samples.

    Uses a 33-tap Kaiser-windowed sinc fractional delay filter when accumulated clock drift is
    below ``drift_threshold``, and local cubic spline interpolation for time-varying clock drift.
    """
    t0 = delay - margin
    if abs(drift) * length <= drift_threshold:
        s_int = int(np.floor(t0))
        frac = t0 - s_int
        if abs(frac) < 1e-4 or abs(frac - 1.0) < 1e-4:
            s = int(np.round(t0))
            out = np.zeros(length, dtype=ref.dtype)
            src = np.arange(length) - s
            ok = (src >= 0) & (src < len(ref))
            out[ok] = ref[src[ok]]
            return out
        half = 16
        n = np.arange(-half, half + 1, dtype=np.float64)
        h = np.sinc(n - frac) * np.kaiser(2 * half + 1, 8.6)
        h /= np.sum(h)
        filt = fftconvolve(ref, h, mode="same")
        out = np.zeros(length, dtype=ref.dtype)
        src = np.arange(length) - s_int
        ok = (src >= 0) & (src < len(filt))
        out[ok] = filt[src[ok]]
        return out
    # time-varying fractional delay: local cubic spline interpolation per chunk
    from scipy.interpolate import CubicSpline
    out = np.zeros(length, dtype=ref.dtype)
    step, pad = 1 << 18, 64
    for i in range(0, length, step):
        t = np.arange(i, min(i + step, length), dtype=np.float64)
        pos = t - (t0 + drift * t)
        lo = max(int(np.floor(pos.min())) - pad, 0)
        hi = min(int(np.ceil(pos.max())) + pad, len(ref))
        if hi - lo < 4:
            continue
        cs = CubicSpline(np.arange(lo, hi), ref[lo:hi], extrapolate=False)
        out[i:i + len(t)] = np.nan_to_num(cs(pos))
    return out
