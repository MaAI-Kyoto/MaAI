"""Linear AEC: dual-filter Improved Proportionate PBFDAF with forward-backward warm-up (offline).

- background filter: Improved Proportionate frequency-domain NLMS (concentrates step weight on
  active early/direct-path partitions and suppresses late-tap gradient noise, with acoustic
  path-change re-convergence when a speaker moves)
- foreground filter: stable filter used for the output (Speex MDF switching criterion)
- warm-up pre-adaptation: pre-converges the filter forward-then-backward over the earliest
  confirmed far-end-only blocks so bleed is cancelled from ``t = 0`` without cold-start lag.
"""
import numpy as np

rfft, irfft = np.fft.rfft, np.fft.irfft


def pbfdaf(mic, ref, block=256, n_part=20, mu_max=0.75, mu_init=None,
           dtd_ratio_db=6.0, adapt_sec_needed=1.5, adapt_mode="far_single", near_hold_ms=300.0,
           sr=16000, far_mask=None, warmup=True):
    """Linearly remove the bleed of ``ref`` from ``mic``.

    Returns:
        dict: e (error = linear AEC output), y (estimated bleed), leak (per block), stats.
    """
    N = block
    K = N + 1
    L = len(mic)
    nblk = int(np.ceil(L / N))
    pad = nblk * N - L
    d_all = np.concatenate([mic, np.zeros(pad)]).astype(np.float64)
    x_all = np.concatenate([ref[:L], np.zeros(pad + max(0, L - len(ref)))])[: nblk * N].astype(np.float64)
    if mu_init is None:
        mu_init = min(mu_max, 0.75)

    # Batch-compute all reference spectra up front
    x_ext = np.concatenate([np.zeros(N), x_all])
    idx = np.arange(nblk)[:, None] * N + np.arange(2 * N)[None, :]
    X_all = rfft(x_ext[idx], axis=1)
    Xpow_all = X_all.real ** 2 + X_all.imag ** 2

    noise_floor = 1e-10 * N
    dtd_ratio = 10 ** (dtd_ratio_db / 10)
    hold_blocks = int(near_hold_ms * 1e-3 * sr / N)

    ed_all = np.sum(d_all.reshape(nblk, N) ** 2, axis=1)
    ex_all = np.sum(x_all.reshape(nblk, N) ** 2, axis=1)

    if far_mask is None:
        far_arr = np.zeros(nblk, dtype=bool)
        hold = 0
        for i in range(nblk):
            if ed_all[i] > dtd_ratio * ex_all[i]:
                hold = hold_blocks
            elif hold > 0:
                hold -= 1
            far_arr[i] = (ex_all[i] > dtd_ratio * ed_all[i]) and (ex_all[i] > noise_floor) and (hold == 0)
    else:
        far_arr = np.asarray(far_mask[:nblk], dtype=bool) & (ex_all > noise_floor)

    w_prior = np.exp(-np.arange(n_part, dtype=np.float64) / 3.5)
    w_prior = (w_prior / w_prior.sum())[:, None]

    Wf = np.zeros((n_part, K), np.complex128)
    Wb = np.zeros((n_part, K), np.complex128)
    Psum = np.zeros(K)
    zN = np.zeros(N)

    def get_Xo(i):
        if i >= n_part - 1 and i - n_part >= 0:
            return X_all[i:i - n_part:-1], Xpow_all[i:i - n_part:-1]
        Xo = np.zeros((n_part, K), np.complex128)
        Xpo = np.zeros((n_part, K), np.float64)
        cnt = min(i + 1, n_part)
        Xo[:cnt] = X_all[i:i - cnt:-1] if i - cnt >= 0 else X_all[i::-1]
        Xpo[:cnt] = Xpow_all[i:i - cnt:-1] if i - cnt >= 0 else Xpow_all[i::-1]
        return Xo, Xpo

    # Forward + backward warm-up on earliest far-end-only blocks so Wf starts converged at t=0
    far_idx = np.flatnonzero(far_arr)
    if warmup and len(far_idx) > 0:
        mw = min(len(far_idx), max(40, int(round(8.0 * sr / N))))
        seq = np.concatenate([far_idx[:mw], far_idx[:mw][::-1]])
        mu_track_warm = min(0.35, mu_max)
        for step_i, bi in enumerate(seq):
            d = d_all[bi * N:(bi + 1) * N]
            Xo, Xpo = get_Xo(int(bi))
            yb = irfft(np.einsum("pk,pk->k", Wb, Xo), 2 * N)[N:]
            eb = d - yb
            Wmag = np.abs(Wb)
            alpha = 0.30 * w_prior + 0.70 * (Wmag + 1e-4) / (Wmag.sum(0, keepdims=True) + n_part * 1e-4)
            Psum = 0.65 * Psum + 0.35 * (alpha * Xpo).sum(0)
            Eb = rfft(np.concatenate([zN, eb]))
            mu = mu_init if step_i < mw else mu_track_warm
            delta = 1e-6 * (Psum.mean() + 1e-10) + noise_floor
            G = np.conj(Xo) * ((mu / (Psum + delta))[None, :] * alpha * Eb[None, :])
            g = irfft(G, 2 * N, axis=1)
            g[:, N:] = 0.0
            Wb += rfft(g, axis=1)
        Wf[:] = Wb

    e_out = np.zeros(nblk * N, np.float32)
    y_out = np.zeros(nblk * N, np.float32)
    leak_out = np.zeros(nblk, np.float32)

    Eh = np.zeros(K)
    Yh = np.zeros(K)
    Pey, Pyy = 1.0, 1.0
    warmed = warmup and len(far_idx) >= 20
    leak = 0.02 if warmed else 0.25
    Davg1 = Davg2 = Dvar1 = Dvar2 = 0.0
    need = max(1, int(adapt_sec_needed * sr / N))
    adapted = warmed
    adapted_blocks = len(far_idx) if warmed else 0
    n_fg_update = n_bg_reset = 0
    ss = 0.35 / n_part
    s_dd = s_ee = 0.0
    best_ratio = 1.0
    change_cnt = 0

    for i in range(nblk):
        sl = slice(i * N, (i + 1) * N)
        d = d_all[sl]
        Xo, Xpo = get_Xo(i)

        yf = irfft(np.einsum("pk,pk->k", Wf, Xo), 2 * N)[N:]
        yb = irfft(np.einsum("pk,pk->k", Wb, Xo), 2 * N)[N:]
        ef = d - yf
        eb = d - yb

        # --- foreground / background decision (Speex MDF) ---
        Sff = float(ef @ ef)
        See = float(eb @ eb)
        Dbf = float((ef - eb) @ (ef - eb)) + 1e-12
        diff = Sff - See
        Davg1 = 0.6 * Davg1 + 0.4 * diff
        Dvar1 = 0.36 * Dvar1 + 0.16 * Sff * Dbf
        Davg2 = 0.85 * Davg2 + 0.15 * diff
        Dvar2 = 0.7225 * Dvar2 + 0.0225 * Sff * Dbf
        if (diff * abs(diff) > Sff * Dbf) or (Davg1 * abs(Davg1) > 0.5 * Dvar1) \
                or (Davg2 * abs(Davg2) > 0.25 * Dvar2):
            Wf[:] = Wb
            ef, yf = eb, yb
            Sff = See
            Davg1 = Davg2 = Dvar1 = Dvar2 = 0.0
            n_fg_update += 1
        elif -diff * abs(diff) > 4.0 * Sff * Dbf:
            Wb[:] = Wf
            eb, yb = ef, yf
            See = Sff
            Davg1 = Davg2 = Dvar1 = Dvar2 = 0.0
            n_bg_reset += 1

        e_out[sl] = ef
        y_out[sl] = yf

        # --- proportionate partition normalization ---
        Wmag = np.abs(Wb)
        alpha = 0.30 * w_prior + 0.70 * (Wmag + 1e-4) / (Wmag.sum(0, keepdims=True) + n_part * 1e-4)
        Psum = 0.65 * Psum + 0.35 * (alpha * Xpo).sum(0)

        ed, ex = float(ed_all[i]), float(ex_all[i])
        far_single = bool(far_arr[i])

        Ef = np.abs(rfft(np.concatenate([zN, ef]))) ** 2
        Yf = np.abs(rfft(np.concatenate([zN, yf]))) ** 2
        Eh_cur = Ef - Eh
        Yh_cur = Yf - Yh
        Eh = 0.95 * Eh + 0.05 * Ef
        Yh = 0.95 * Yh + 0.05 * Yf
        pyy = float(Yh_cur @ Yh_cur)
        if pyy > 0 and far_single:
            Pey = (1 - ss) * Pey + ss * float(Eh_cur @ Yh_cur)
            Pyy = max((1 - ss) * Pyy + ss * pyy, 1e-20)
        leak = float(np.clip(Pey / Pyy, 0.005, 1.0)) if adapted else leak
        leak_out[i] = leak

        mu = None
        if far_single:
            if ex > 200.0 * noise_floor and ed > 50.0 * noise_floor:
                s_dd = 0.85 * s_dd + 0.15 * ed if s_dd > 0 else ed
                s_ee = 0.85 * s_ee + 0.15 * See if s_ee > 0 else See
                cur_ratio = s_ee / (s_dd + 1e-15)
                if adapted:
                    best_ratio = min(best_ratio * 1.0005, cur_ratio)
                    if best_ratio < 0.22 and cur_ratio > max(0.45, 4.5 * best_ratio):
                        adapted = False
                        adapted_blocks = need // 2
                        leak = max(leak, 0.35)
                        Pey = 0.35 * Pyy
                        best_ratio = cur_ratio

            Eb = rfft(np.concatenate([zN, eb]))
            Ebp = Eb.real ** 2 + Eb.imag ** 2
            Ybp = np.abs(rfft(np.concatenate([zN, yb]))) ** 2
            if not adapted:
                mu = np.full(K, mu_init)
                adapted_blocks += 1
                if adapted_blocks >= need:
                    adapted = True
            else:
                mu = np.minimum(mu_max, 1.5 * leak * Ybp / (Ebp + 1e-12))
        elif adapted and adapt_mode != "far_single" and ed <= dtd_ratio * ex and ex > noise_floor:
            Eb = rfft(np.concatenate([zN, eb]))
            Ebp = Eb.real ** 2 + Eb.imag ** 2
            Ybp = np.abs(rfft(np.concatenate([zN, yb]))) ** 2
            mu = np.minimum(mu_max, leak * Ybp / (Ebp + 1e-12))

        if mu is not None:
            delta = 1e-6 * (Psum.mean() + 1e-10) + noise_floor
            G = np.conj(Xo) * ((mu / (Psum + delta))[None, :] * alpha * Eb[None, :])
            g = irfft(G, 2 * N, axis=1)
            g[:, N:] = 0.0  # gradient constraint (linear convolution)
            Wb += rfft(g, axis=1)

    stats = dict(adapted=adapted, fg_updates=n_fg_update, bg_resets=n_bg_reset,
                 final_leak=leak, median_leak=float(np.median(leak_out[leak_out > 0])) if np.any(leak_out > 0) else None)
    return dict(e=e_out[:L], y=y_out[:L], leak=leak_out, stats=stats)
