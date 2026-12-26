"""Online delay estimation and gain-invariant bidirectional double-talk detection (GCC-PHAT).

In the real-time version the AEC reference alignment is fixed (the mic is only delayed by
``margin`` samples) and the bleed delay itself is absorbed by the adaptive filter.
``BidirectionalDTD`` also uses instantaneous PHAT time-of-flight causality to calibrate the
directional bleed coupling (making double-talk detection invariant to microphone gain mismatch
and close-mic strong bleed) while tracking smoothed delays for monitoring and AES alignment.
"""
import numpy as np

rfft, irfft = np.fft.rfft, np.fft.irfft


class OnlineDelayEstimator:
    def __init__(self, hop=256, sr=16000, max_lag_ms=30.0, dtd_ratio_db=6.0, forget_sec=30.0,
                 update_sec=1.0, min_frames=200):
        self.hop = hop
        self.frame = 2 * hop
        self.max_lag = int(max_lag_ms * 1e-3 * sr)
        self.nfft = 4 * hop
        while self.nfft <= 2 * self.max_lag:
            self.nfft *= 2
        self.win = np.hanning(self.frame)
        self.dtd = 10 ** (dtd_ratio_db / 10)
        self.energy_floor = 1e-8 * (self.frame / 512.0)
        self.lam = 1.0 - hop / (forget_sec * sr)
        self.update_every = max(1, int(update_sec * sr / hop))
        self.min_frames = min_frames
        self.bm = np.zeros(self.frame)
        self.br = np.zeros(self.frame)
        self.S = np.zeros(self.nfft // 2 + 1, np.complex128)
        self.n_used = 0
        self.t = 0
        self.delay = None      # [samples] (positive: reference leads = usual bleed)
        self.strength = 0.0

    def process(self, mic, ref):
        h = self.hop
        self.bm[:h], self.bm[h:] = self.bm[h:], mic
        self.br[:h], self.br[h:] = self.br[h:], ref
        self.t += 1
        em, er = self.bm @ self.bm, self.br @ self.br
        if er > self.dtd * em and er > self.energy_floor:
            M = rfft(self.bm * self.win, self.nfft)
            R = rfft(self.br * self.win, self.nfft)
            self.S = self.lam * self.S + M * np.conj(R)
            self.n_used += 1
        if self.t % self.update_every == 0 and self.n_used >= self.min_frames:
            P = self.S / (np.abs(self.S) + 1e-20)
            cc = irfft(P, self.nfft)
            cc = np.concatenate([cc[-self.max_lag:], cc[: self.max_lag + 1]])
            k = int(np.argmax(cc))
            frac = 0.0
            if 0 < k < len(cc) - 1:
                a, b, c = cc[k - 1], cc[k], cc[k + 1]
                den = a - 2 * b + c
                frac = 0.5 * (a - c) / den if den != 0 else 0.0
            self.delay = k - self.max_lag + frac
            self.strength = float(cc[k])
        return self.delay


class BidirectionalDTD:
    """Gain-invariant bidirectional double-talk detector & online GCC-PHAT delay estimator.

    Uses instantaneous PHAT causal lag dominance (which is amplitude-invariant) to learn the
    steady-state log energy ratio ``10 log10(E_A / E_B)`` during B-only speech (``mu_b``) and
    A-only speech (``mu_a``). Their midpoint ``(mu_a + mu_b) / 2`` captures any preamp gain
    mismatch between the two mics, while ``(mu_a - mu_b) / 2`` captures the acoustic bleed
    attenuation.
    """

    def __init__(self, hop=256, sr=16000, dtd_ratio_db=6.0, near_hold_ms=300.0, max_lag_ms=30.0,
                 forget_sec=30.0, update_sec=1.0, auto_calibrate=True):
        self.hop = hop
        self.frame = 2 * hop
        self.max_lag = int(max_lag_ms * 1e-3 * sr)
        self.min_sep = max(1, int(round(0.35e-3 * sr)))
        self.nfft = 4 * hop
        while self.nfft <= 2 * self.max_lag:
            self.nfft *= 2
        self.win = np.hanning(self.frame)
        self.init_db = float(dtd_ratio_db)
        self.auto_calibrate = bool(auto_calibrate)
        self.mu_b = -self.init_db
        self.mu_a = +self.init_db
        self.n_b = 0
        self.n_a = 0
        self.prev_b_dom = False
        self.prev_a_dom = False

        self.hold_blocks = int(near_hold_ms * 1e-3 * sr / hop)
        self.hold_a = 0
        self.hold_b = 0
        self.noise_floor = 1e-10 * self.frame
        self.ba = np.zeros(self.frame)
        self.bb = np.zeros(self.frame)
        self.ea_avg = 0.0
        self.eb_avg = 0.0

        self.lam = 1.0 - hop / (forget_sec * sr)
        self.update_every = max(1, int(update_sec * sr / hop))
        self.min_used = max(20, int(round(0.96 * sr / hop)))
        self.S_ba = np.zeros(self.nfft // 2 + 1, np.complex128)
        self.S_ab = np.zeros(self.nfft // 2 + 1, np.complex128)
        self.P_short = np.zeros(self.nfft // 2 + 1, np.complex128)
        self.sqrt_nfft = float(np.sqrt(self.nfft))
        self.n_used_ba = 0
        self.n_used_ab = 0
        self.t = 0
        self.delay_ba = None
        self.delay_ab = None
        self.strength_ba = 0.0
        self.strength_ab = 0.0

    def process(self, a, b):
        """Process one synchronous raw block pair ``(a, b)``.

        Returns:
            tuple: ``(far_for_a, far_for_b, ratio_ba, ratio_ab)``.
        """
        h = self.hop
        self.ba[:h], self.ba[h:] = self.ba[h:], a
        self.bb[:h], self.bb[h:] = self.bb[h:], b
        self.t += 1

        ea = float(a @ a)
        eb = float(b @ b)
        fa = float(self.ba @ self.ba)
        fb = float(self.bb @ self.bb)
        active = max(fa, fb) > self.noise_floor

        z_pos = z_neg = 0.0
        MA = MB = None
        if active:
            MA = rfft(self.ba * self.win, self.nfft)
            MB = rfft(self.bb * self.win, self.nfft)
            C = MA * np.conj(MB)
            P = C / (np.abs(C) + 1e-20)
            self.P_short = 0.55 * self.P_short + 0.45 * P
            cc = irfft(self.P_short, self.nfft)
            ms = self.min_sep
            cc_pos = float(np.max(cc[ms:self.max_lag + 1]))
            cc_neg = float(np.max(cc[-self.max_lag:-ms + 1])) if ms > 1 else float(np.max(cc[-self.max_lag:]))
            # Z-score normalization makes PHAT peak thresholds invariant to sample rate / FFT length
            z_pos = cc_pos * self.sqrt_nfft
            z_neg = cc_neg * self.sqrt_nfft

            if self.auto_calibrate:
                L_ab = 10.0 * np.log10((fa + 1e-20) / (fb + 1e-20))
                self.ea_avg = 0.92 * self.ea_avg + 0.08 * fa if self.ea_avg > 0 else fa
                self.eb_avg = 0.92 * self.eb_avg + 0.08 * fb if self.eb_avg > 0 else fb

                b_dom = (z_pos > 4.0) and (z_pos > 2.0 * max(z_neg, 1.0)) and (fb > 0.35 * self.eb_avg)
                a_dom = (z_neg > 4.0) and (z_neg > 2.0 * max(z_pos, 1.0)) and (fa > 0.35 * self.ea_avg)

                if b_dom and self.prev_b_dom and L_ab < self.mu_a - 4.0:
                    if self.n_b == 0:
                        self.mu_b = float(np.clip(L_ab, -24.0, self.mu_a - 4.0))
                    else:
                        alpha = 0.18 if self.n_b < 15 else 0.04
                        self.mu_b = float(np.clip((1.0 - alpha) * self.mu_b + alpha * L_ab, -24.0, self.mu_a - 4.0))
                    self.n_b += 1

                if a_dom and self.prev_a_dom and L_ab > self.mu_b + 4.0:
                    if self.n_a == 0:
                        self.mu_a = float(np.clip(L_ab, self.mu_b + 4.0, 24.0))
                    else:
                        alpha = 0.18 if self.n_a < 15 else 0.04
                        self.mu_a = float(np.clip((1.0 - alpha) * self.mu_a + alpha * L_ab, self.mu_b + 4.0, 24.0))
                    self.n_a += 1

                self.prev_b_dom = b_dom
                self.prev_a_dom = a_dom
        else:
            self.P_short *= 0.5
            self.prev_b_dom = False
            self.prev_a_dom = False

        if self.auto_calibrate:
            if self.n_a >= 8 and self.n_b >= 8:
                M = 0.5 * (self.mu_a + self.mu_b)
                S = max(0.5 * (self.mu_a - self.mu_b), 2.5)
                delta_far = float(np.clip(0.70 * S, 2.0, self.init_db + 1.0))
                delta_hold = float(np.clip(0.58 * S, 1.8, self.init_db))
                thr_b_db = M - delta_far
                thr_a_db = M + delta_far
            else:
                # Before both talkers have been observed, keep symmetric 0-dB midpoint unless strong
                # bleed (> -init_db + 1.5 dB) has already been measured on the active direction.
                M = 0.0
                delta_hold = self.init_db
                thr_b_db = max(-self.init_db, self.mu_b + 2.2) if self.n_b >= 4 else -self.init_db
                thr_a_db = min(+self.init_db, self.mu_a - 2.2) if self.n_a >= 4 else +self.init_db
                thr_b_db = min(thr_b_db, thr_a_db - 3.5)
        else:
            M = 0.0
            delta_hold = self.init_db
            thr_b_db = -self.init_db
            thr_a_db = +self.init_db

        L_blk = 10.0 * np.log10((ea + 1e-20) / (eb + 1e-20))
        if active and L_blk > M + delta_hold:
            self.hold_a = self.hold_blocks
        elif self.hold_a > 0:
            self.hold_a -= 1

        if active and L_blk < M - delta_hold:
            self.hold_b = self.hold_blocks
        elif self.hold_b > 0:
            self.hold_b -= 1

        if self.auto_calibrate:
            phat_ok_b = (z_pos >= 1.2 * max(z_neg, 0.0)) or (max(z_pos, z_neg) < 2.8)
            phat_ok_a = (z_neg >= 1.2 * max(z_pos, 0.0)) or (max(z_pos, z_neg) < 2.8)
        else:
            phat_ok_b = phat_ok_a = True

        blk_floor = 0.25 * self.noise_floor
        far_for_a = active and (eb > blk_floor) and (L_blk < thr_b_db) and phat_ok_b and (self.hold_a == 0)
        far_for_b = active and (ea > blk_floor) and (L_blk > thr_a_db) and phat_ok_a and (self.hold_b == 0)

        if far_for_a and MA is not None:
            self.S_ba = self.lam * self.S_ba + MA * np.conj(MB)
            self.n_used_ba += 1
        if far_for_b and MA is not None:
            self.S_ab = self.lam * self.S_ab + MB * np.conj(MA)
            self.n_used_ab += 1

        if self.t % self.update_every == 0:
            if self.n_used_ba >= self.min_used:
                self.delay_ba, self.strength_ba = self._extract_delay(self.S_ba)
            if self.n_used_ab >= self.min_used:
                self.delay_ab, self.strength_ab = self._extract_delay(self.S_ab)

        ratio_ba = 10.0 ** (thr_b_db / 10.0)
        ratio_ab = 10.0 ** (-thr_a_db / 10.0)
        return far_for_a, far_for_b, ratio_ba, ratio_ab

    def _extract_delay(self, S):
        P = S / (np.abs(S) + 1e-20)
        cc = irfft(P, self.nfft)
        cc = np.concatenate([cc[-self.max_lag:], cc[:self.max_lag + 1]])
        k = int(np.argmax(cc))
        frac = 0.0
        if 0 < k < len(cc) - 1:
            y0, y1, y2 = cc[k - 1], cc[k], cc[k + 1]
            den = y0 - 2 * y1 + y2
            frac = 0.5 * (y0 - y2) / den if den != 0 else 0.0
        return k - self.max_lag + frac, float(cc[k])
