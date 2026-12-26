"""Helpers shared by the real-time and offline bleed-removal modules."""
from collections import deque

import numpy as np


def resolve_frame_params(sr, block=None, margin=None, nfft=None):
    """Resolve sample-count parameters scaled to ``sr`` (16 ms block, 2 ms margin, 32 ms FFT).

    Exact values for standard sample rates:
        - 16000 Hz: block=256, margin=32, nfft=512  (hop=128)
        - 24000 Hz: block=384, margin=48, nfft=768  (hop=192)
        - 48000 Hz: block=768, margin=96, nfft=1536 (hop=384)
    """
    sr = int(sr)
    if sr <= 0:
        raise ValueError(f"Sample rate must be positive, got {sr}")
    hop_ref = max(4, int(round(sr * 128 / 16000 / 4)) * 4)
    block = 2 * hop_ref if block is None else int(block)
    margin = max(1, int(round(sr * 32 / 16000))) if margin is None else int(margin)
    if nfft is None:
        nfft = 4 * hop_ref
        if block % (nfft // 4) != 0 and block % 2 == 0:
            nfft = 2 * block
    else:
        nfft = int(nfft)
    return block, margin, nfft


def erb_bands(K, sr, n_bands=48, min_bins=2):
    """ERB-spaced triangular filter bank whose weights sum to 1 at every bin.

    Returns:
        tuple: (W of shape (n_bands', K), band center frequencies [Hz]).
    """
    nfft = 2 * (K - 1)
    erb = lambda x: 21.4 * np.log10(1 + 0.00437 * x)
    inv = lambda e: (10 ** (e / 21.4) - 1) / 0.00437
    centers = inv(np.linspace(erb(0), erb(sr / 2), n_bands))
    cbin = np.unique(np.round(centers / (sr / nfft)).astype(int))
    # Drop centers closer than min_bins
    keep = [cbin[0]]
    for c in cbin[1:]:
        if c - keep[-1] >= min_bins:
            keep.append(c)
    if keep[-1] != K - 1:
        keep[-1] = K - 1
    c = np.array(keep)
    k = np.arange(K)
    W = np.zeros((len(c), K))
    for i in range(len(c)):
        if i > 0:
            lo = c[i - 1]
            up = (k >= lo) & (k <= c[i])
            W[i, up] = (k[up] - lo) / max(c[i] - lo, 1)
        if i < len(c) - 1:
            hi = c[i + 1]
            dn = (k >= c[i]) & (k <= hi)
            W[i, dn] = (hi - k[dn]) / max(hi - c[i], 1)
        W[i, c[i]] = 1.0
    W /= W.sum(0, keepdims=True)
    return W, c * sr / nfft


class _MinStat:
    """Stationary noise PSD estimate by minimum statistics (sub-window method)."""

    def __init__(self, K, sub_len, n_sub, bias=1.65):
        self.sub_len, self.n_sub, self.bias = sub_len, n_sub, bias
        self.P = None
        self.cur = np.full(K, np.inf)
        self.mins = deque(maxlen=n_sub)
        self.cnt = 0

    def update(self, p):
        self.P = p.copy() if self.P is None else 0.85 * self.P + 0.15 * p
        np.minimum(self.cur, self.P, out=self.cur)
        self.cnt += 1
        if self.cnt >= self.sub_len:
            self.mins.append(self.cur.copy())
            self.cur = np.full_like(self.cur, np.inf)
            self.cnt = 0
        m = self.cur
        for x in self.mins:
            m = np.minimum(m, x)
        return self.bias * m
