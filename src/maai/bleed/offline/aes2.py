"""Residual bleed suppression v2 (offline, musical-noise-reduced, pre-warmed & vectorized).

  1. Band gains: gains are computed on ERB-spaced bands and interpolated back to bins with
     triangular windows (as in WebRTC AEC3), which removes independent per-bin gain fluctuation
     (= musical noise).
  2. Decision-directed a-priori SER (Ephraim-Malah) Wiener gain: smoother over time than the
     instantaneous 1 - beta*R/|E|^2 and less distortion of the near-end voice.
  3. Near-end speech detection + deep suppression of non-speech segments. Being offline, the mask
     is widened with look-ahead (pre_ms) and hangover (post_ms) so onsets/offsets are not cut.
  4. Comfort noise: the stationary background of the near-end mic (minimum statistics) is added
     back with random phase in proportion to what the suppression removed, keeping the output
     background at the input level.
  5. 75% overlap (hop = nfft/4) for smoother gain changes over time.
  6. Pre-warming on earliest far-end-only frames + regularized power-path NLMS so residual
     bleed suppression is calibrated from ``t = 0`` without divergence on suppressed refine bins.
"""
import numpy as np

from .._bands import _MinStat, erb_bands, resolve_frame_params

rfft, irfft = np.fft.rfft, np.fft.irfft


def residual_echo_suppress_v2(e, y, mic, ref, sr=16000, nfft=None, hop=None, beta=0.7, floor_db=-25.0,
                              t60=0.35, dtd_ratio_db=6.0, near_hold_ms=300.0, leak_alpha=0.006,
                              leak_min=5e-4, n_pow_taps=None, pow_mu=0.14, use_pow_path=True,
                              n_bands=48, dd_alpha=0.6, absent_db=-30.0, near_thr_db=3.0,
                              pre_ms=60.0, post_ms=250.0, cng=1.0, res_cap=True, warmup=True,
                              base_learn_mask=None, max_ratio=None, partner_ratio=None,
                              seed=0, return_clean=False):
    blk_default, _, nfft_default = resolve_frame_params(sr, nfft=nfft)
    if nfft is None:
        nfft = nfft_default
    hop = hop or nfft // 4
    K = nfft // 2 + 1
    energy_floor = 1e-8 * (nfft / 512.0)
    win = np.sqrt(np.hanning(nfft + 1)[:nfft])
    ola_scale = hop / (nfft / 2)
    if n_pow_taps is None:
        n_pow_taps = max(1, int(round(0.14 * sr / hop)))
    L = len(e)
    nfr = int(np.ceil(L / hop)) + nfft // hop
    tot = nfr * hop + nfft
    pad_lead = nfft - hop
    pad = lambda s: np.concatenate([np.zeros(pad_lead), s.astype(np.float64),
                                    np.zeros(tot - pad_lead - len(s))])
    e_p, y_p, m_p, r_p = pad(e), pad(y), pad(mic[:L]), pad(ref[:L])

    floor = 10.0 ** (floor_db / 10.0)
    absent = 10.0 ** (absent_db / 10.0)
    decay = 10.0 ** (-6.0 * hop / sr / t60) if t60 > 0 else 0.0
    dtd = 10.0 ** (dtd_ratio_db / 10.0)
    if max_ratio is None:
        max_ratio = 1.0 / dtd
    if partner_ratio is None:
        partner_ratio = 1.0 / dtd
    near_thr = 10.0 ** (near_thr_db / 10.0)
    hold_frames = int(near_hold_ms * 1e-3 * sr / hop)
    W, fc = erb_bands(K, sr, n_bands)
    speech = (fc >= 200) & (fc <= 4000)

    # Batch-compute STFTs for all frames
    idx = np.arange(nfr)[:, None] * hop + np.arange(nfft)[None, :]
    E_all = rfft(e_p[idx] * win[None, :], axis=1)
    Y_all = rfft(y_p[idx] * win[None, :], axis=1)
    X_all = rfft(r_p[idx] * win[None, :], axis=1)
    Ep_all = E_all.real ** 2 + E_all.imag ** 2
    Yp_all = Y_all.real ** 2 + Y_all.imag ** 2
    Xp_all = X_all.real ** 2 + X_all.imag ** 2
    em_all = np.sum(m_p[idx] ** 2, axis=1)
    er_all = np.sum(r_p[idx] ** 2, axis=1)

    inv_partner = 1.0 / max(partner_ratio, 1e-6)
    near_dom = em_all > inv_partner * er_all
    idx_nd = np.flatnonzero(near_dom)
    if len(idx_nd):
        d_nd = np.zeros(nfr + 1, dtype=np.int32)
        np.add.at(d_nd, np.maximum(idx_nd - 2, 0), 1)
        np.add.at(d_nd, np.minimum(idx_nd + hold_frames + 1, nfr), -1)
        hold_mask = np.cumsum(d_nd)[:nfr] > 0
    else:
        hold_mask = np.zeros(nfr, dtype=bool)

    if base_learn_mask is not None:
        learn_all = np.asarray(base_learn_mask, dtype=bool) & (er_all > energy_floor) & (em_all < max_ratio * er_all)
    else:
        learn_all = (em_all < max_ratio * er_all) & (er_all > energy_floor) & (~hold_mask)

    num = np.full(K, 1e-10)
    den = np.full(K, 1e-9)
    H = np.zeros((n_pow_taps, K))
    Xhist = np.zeros((n_pow_taps, K))
    xpow = 1e-10

    # Pre-warm residual model on earliest far-end-only frames so t=0 starts calibrated
    learn_frames = np.flatnonzero(learn_all)
    if warmup and len(learn_frames) > 0:
        max_w = min(len(learn_frames), max(60, int(round(8.0 * sr / hop))))
        for t in learn_frames[:max_w]:
            t0_h = max(0, t - n_pow_taps + 1)
            cnt = t - t0_h + 1
            Xhist[:] = 0.0
            Xhist[:cnt] = Xp_all[t:t - cnt:-1] if t - cnt >= 0 else Xp_all[t::-1]
            Ep, Yp, Xp = Ep_all[t], Yp_all[t], Xp_all[t]
            Hx = (H * Xhist).sum(0)
            xpow = 0.99 * xpow + 0.01 * float(Xp.sum())
            num = (1 - leak_alpha) * num + leak_alpha * Ep
            den = (1 - leak_alpha) * den + leak_alpha * Yp
            if use_pow_path:
                err = Ep - Hx
                reg = 1e-4 * (xpow / K) ** 2
                H += pow_mu * err * Xhist / ((Xhist ** 2).sum(0) + reg + 1e-20)
                np.maximum(H, 0.0, out=H)

    Xhist[:] = 0.0
    R = np.zeros(K)
    R_all = np.zeros((nfr, K), dtype=np.float64)
    N_all = np.zeros((nfr, K), dtype=np.float64)
    ms = _MinStat(K, sub_len=max(1, int(0.25 * sr / hop)), n_sub=6)

    for t in range(nfr):
        Ep, Yp, Xp = Ep_all[t], Yp_all[t], Xp_all[t]
        Xhist[1:] = Xhist[:-1]
        Xhist[0] = Xp
        Hx = (H * Xhist).sum(0)
        if learn_all[t]:
            xpow = 0.99 * xpow + 0.01 * float(Xp.sum())
            num = (1 - leak_alpha) * num + leak_alpha * Ep
            den = (1 - leak_alpha) * den + leak_alpha * Yp
            if use_pow_path:
                err = Ep - Hx
                reg = 1e-4 * (xpow / K) ** 2
                H += pow_mu * err * Xhist / ((Xhist ** 2).sum(0) + reg + 1e-20)
                np.maximum(H, 0.0, out=H)
        leak = np.clip(num / den, leak_min, 1.0)
        R = np.maximum(leak * Yp, decay * R)
        if use_pow_path:
            R = np.maximum(R, Hx)
        if res_cap:
            R = np.minimum(R, Ep)
        R_all[t] = R
        N_all[t] = ms.update(Ep)

    Eb_all = Ep_all @ W.T
    Rb_all = R_all @ W.T + 1e-20
    Nb_all = N_all @ W.T

    near_pow = np.maximum(Eb_all - 2.0 * beta * Rb_all - Nb_all, 0.0)[:, speech].sum(1)
    raw = near_pow > near_thr * (beta * Rb_all + Nb_all)[:, speech].sum(1)

    # near-end speech mask with look-ahead / hangover -> smooth 0..1 presence
    pre = int(pre_ms * 1e-3 * sr / hop)
    post = int(post_ms * 1e-3 * sr / hop)
    idx_on = np.flatnonzero(raw)
    mask = np.zeros(nfr, float)
    if len(idx_on):
        d = np.zeros(nfr + 1)
        np.add.at(d, np.maximum(idx_on - pre, 0), 1)
        np.add.at(d, np.minimum(idx_on + post + 1, nfr), -1)
        mask = (np.cumsum(d)[:nfr] > 0).astype(float)
    a = np.exp(-hop / (0.02 * sr))
    sm = mask.copy()
    for i in range(1, nfr):
        sm[i] = max(mask[i], a * sm[i - 1] + (1 - a) * mask[i])
    for i in range(nfr - 2, -1, -1):
        sm[i] = max(sm[i], a * sm[i + 1] + (1 - a) * sm[i])
    presence = np.clip(sm, 0, 1)

    Gb_all = np.zeros_like(Eb_all)
    Gb_prev = None
    for t in range(nfr):
        Eb, Rb = Eb_all[t], Rb_all[t]
        gamma = Eb / (beta * Rb)
        if Gb_prev is None:
            xi = np.maximum(gamma - 1, 0)
        else:
            xi = dd_alpha * (Gb_prev ** 2) * Eb_prev / (beta * Rb_prev) + (1 - dd_alpha) * np.maximum(gamma - 1, 0)
        Gb = np.maximum(xi / (1 + xi), floor)
        Gb_prev, Eb_prev, Rb_prev = Gb, Eb, Rb
        pr = presence[t]
        if pr < 1:
            Gb = Gb * (pr + (1 - pr) * absent)
        Gb_all[t] = Gb

    G_all = Gb_all @ W
    mean_gain = float(G_all.mean())
    O_nc_all = E_all * G_all
    frames_nc = irfft(O_nc_all, nfft, axis=1) * (win[None, :] * ola_scale)

    rng = np.random.default_rng(seed)
    if cng > 0:
        cn = np.sqrt(np.maximum(N_all * (1 - G_all ** 2), 0.0) * cng)
        O_all = O_nc_all + cn * np.exp(2j * np.pi * rng.random((nfr, K)))
        frames_out = irfft(O_all, nfft, axis=1) * (win[None, :] * ola_scale)
    else:
        frames_out = frames_nc

    out = np.zeros(tot)
    out_nc = np.zeros(tot)
    for t in range(nfr):
        s = t * hop
        out[s:s + nfft] += frames_out[t]
        out_nc[s:s + nfft] += frames_nc[t]

    sl = slice(pad_lead, pad_lead + L)
    stats = dict(mean_gain=mean_gain, near_presence_ratio=float(presence.mean()),
                 n_bands=int(W.shape[0]), _learn_mask=learn_all)
    if return_clean:
        return out[sl].astype(np.float32), stats, out_nc[sl].astype(np.float32)
    return out[sl].astype(np.float32), stats
