"""Streaming linear AEC: dual-filter Improved Proportionate PBFDAF (IPNLMS-PBFDAF).

Each ``process()`` call handles ``block`` samples (default 16 ms) without adding latency
(the overlap-save output is time-aligned with the input block).

- background: Improved Proportionate frequency-domain NLMS (concentrates step-size weight on active
  early/direct-path partitions while suppressing late-tap gradient noise, with acoustic path-change
  re-convergence when a speaker moves)
- foreground: stable filter used for the output. Copied from / restored to the background
  following the Speex MDF criterion.
- Adaptation happens only in "far-end only" blocks and is frozen for ``near_hold_ms`` after the
  near-end talker speaks.
"""
import numpy as np

rfft, irfft = np.fft.rfft, np.fft.irfft


class PBFDAFStream:
    def __init__(self, block=256, n_part=20, mu_max=0.75, mu_init=None, dtd_ratio_db=6.0,
                 adapt_sec_needed=1.5, near_hold_ms=300.0, sr=16000):
        self.N = N = block
        self.K = K = N + 1
        self.P = n_part
        self.mu_max = mu_max
        self.mu_init = min(mu_max, 0.75) if mu_init is None else mu_init
        self.dtd_ratio = 10 ** (dtd_ratio_db / 10)
        self.need = max(1, int(adapt_sec_needed * sr / N))
        self.hold_blocks = int(near_hold_ms * 1e-3 * sr / N)
        self.noise_floor = 1e-10 * N
        self.ss = 0.35 / n_part

        w_prior = np.exp(-np.arange(n_part, dtype=np.float64) / 3.5)
        self.w_prior = (w_prior / w_prior.sum())[:, None]

        self.X = np.zeros((n_part, K), np.complex128)   # reference spectrum history (0 = newest)
        self.Xpow = np.zeros((n_part, K), np.float64)
        self.Wf = np.zeros((n_part, K), np.complex128)
        self.Wb = np.zeros((n_part, K), np.complex128)
        self.x_prev = np.zeros(N)
        self.zN = np.zeros(N)
        self.Psum = np.zeros(K)
        self.Eh = np.zeros(K)
        self.Yh = np.zeros(K)
        self.Pey = self.Pyy = 1.0
        self.leak = 0.25
        self.D = [0.0, 0.0, 0.0, 0.0]  # Davg1, Davg2, Dvar1, Dvar2
        self.adapted_blocks = 0
        self.adapted = False
        self.hold = 0
        self.n_fg_update = self.n_bg_reset = 0
        self.far_single = False

        # Acoustic path-change detector
        self.s_dd = 0.0
        self.s_ee = 0.0
        self.best_ratio = 1.0
        self.change_cnt = 0

    def reset_filters(self):
        self.Wf[:] = 0
        self.Wb[:] = 0
        self.adapted = False
        self.adapted_blocks = 0
        self.s_dd = self.s_ee = 0.0
        self.best_ratio = 1.0
        self.change_cnt = 0

    def process(self, d, x, far_single_ext=None):
        """d: mic block, x: reference block (length ``block``). Returns (e=cleaned, y=estimated bleed)."""
        N, zN = self.N, self.zN
        d = np.asarray(d, np.float64)
        x = np.asarray(x, np.float64)
        self.X[1:] = self.X[:-1]
        self.Xpow[1:] = self.Xpow[:-1]
        X0 = rfft(np.concatenate([self.x_prev, x]))
        self.X[0] = X0
        self.Xpow[0] = X0.real ** 2 + X0.imag ** 2
        self.x_prev = x
        Xo = self.X

        yf = irfft(np.einsum("pk,pk->k", self.Wf, Xo), 2 * N)[N:]
        yb = irfft(np.einsum("pk,pk->k", self.Wb, Xo), 2 * N)[N:]
        ef = d - yf
        eb = d - yb

        # foreground / background decision (Speex MDF)
        Sff, See = float(ef @ ef), float(eb @ eb)
        Dbf = float((ef - eb) @ (ef - eb)) + 1e-12
        diff = Sff - See
        Davg1, Davg2, Dvar1, Dvar2 = self.D
        Davg1 = 0.6 * Davg1 + 0.4 * diff
        Dvar1 = 0.36 * Dvar1 + 0.16 * Sff * Dbf
        Davg2 = 0.85 * Davg2 + 0.15 * diff
        Dvar2 = 0.7225 * Dvar2 + 0.0225 * Sff * Dbf
        if (diff * abs(diff) > Sff * Dbf) or (Davg1 * abs(Davg1) > 0.5 * Dvar1) \
                or (Davg2 * abs(Davg2) > 0.25 * Dvar2):
            self.Wf[:] = self.Wb
            ef, yf = eb, yb
            Sff = See
            Davg1 = Davg2 = Dvar1 = Dvar2 = 0.0
            self.n_fg_update += 1
        elif -diff * abs(diff) > 4.0 * Sff * Dbf:
            self.Wb[:] = self.Wf
            eb, yb = ef, yf
            See = Sff
            Davg1 = Davg2 = Dvar1 = Dvar2 = 0.0
            self.n_bg_reset += 1
        self.D = [Davg1, Davg2, Dvar1, Dvar2]

        # Proportionate partition weights (concentrate step size on active direct/early partitions)
        Wmag = np.abs(self.Wb)
        alpha = 0.30 * self.w_prior + 0.70 * (Wmag + 1e-4) / (Wmag.sum(0, keepdims=True) + self.P * 1e-4)
        self.Psum = 0.65 * self.Psum + 0.35 * (alpha * self.Xpow).sum(0)

        ed, ex = float(d @ d), float(x @ x)
        if far_single_ext is None:
            if ed > self.dtd_ratio * ex:
                self.hold = self.hold_blocks
            elif self.hold > 0:
                self.hold -= 1
            far_single = ex > self.dtd_ratio * ed and ex > self.noise_floor and self.hold == 0
        else:
            far_single = bool(far_single_ext) and ex > self.noise_floor
        self.far_single = far_single

        # leak (residual / estimated bleed) estimate, updated only in far-end-only blocks
        Ef = np.abs(rfft(np.concatenate([zN, ef]))) ** 2
        Yf = np.abs(rfft(np.concatenate([zN, yf]))) ** 2
        Eh_cur, Yh_cur = Ef - self.Eh, Yf - self.Yh
        self.Eh = 0.95 * self.Eh + 0.05 * Ef
        self.Yh = 0.95 * self.Yh + 0.05 * Yf
        pyy = float(Yh_cur @ Yh_cur)
        if pyy > 0 and far_single:
            self.Pey = (1 - self.ss) * self.Pey + self.ss * float(Eh_cur @ Yh_cur)
            self.Pyy = max((1 - self.ss) * self.Pyy + self.ss * pyy, 1e-20)
        if self.adapted:
            self.leak = float(np.clip(self.Pey / self.Pyy, 0.005, 1.0))

        if far_single:
            # Re-open fast adaptation when smoothed high-SNR error rises sharply above converged level
            if ex > 200.0 * self.noise_floor and ed > 50.0 * self.noise_floor:
                self.s_dd = 0.85 * self.s_dd + 0.15 * ed if self.s_dd > 0 else ed
                self.s_ee = 0.85 * self.s_ee + 0.15 * See if self.s_ee > 0 else See
                cur_ratio = self.s_ee / (self.s_dd + 1e-15)
                if self.adapted:
                    self.best_ratio = min(self.best_ratio * 1.0005, cur_ratio)
                    if self.best_ratio < 0.22 and cur_ratio > max(0.45, 4.5 * self.best_ratio):
                        self.adapted = False
                        self.adapted_blocks = self.need // 2
                        self.leak = max(self.leak, 0.35)
                        self.Pey = 0.35 * self.Pyy
                        self.best_ratio = cur_ratio

            Eb = rfft(np.concatenate([zN, eb]))
            Ebp = Eb.real ** 2 + Eb.imag ** 2
            Ybp = np.abs(rfft(np.concatenate([zN, yb]))) ** 2
            if not self.adapted:
                mu = np.full(self.K, self.mu_init)
                self.adapted_blocks += 1
                self.adapted = self.adapted_blocks >= self.need
            else:
                # Valin's per-bin step size shrinks toward 0 whenever residual error jumps (double-talk immunity)
                mu = np.minimum(self.mu_max, 1.5 * self.leak * Ybp / (Ebp + 1e-12))

            delta = 1e-6 * (self.Psum.mean() + 1e-10) + self.noise_floor
            G = np.conj(Xo) * ((mu / (self.Psum + delta))[None, :] * alpha * Eb[None, :])
            g = irfft(G, 2 * N, axis=1)
            g[:, N:] = 0.0  # gradient constraint
            self.Wb += rfft(g, axis=1)
        return ef, yf

    def stats(self):
        return dict(adapted=self.adapted, leak=self.leak, fg_updates=self.n_fg_update, bg_resets=self.n_bg_reset)
