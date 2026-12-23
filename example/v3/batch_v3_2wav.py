#!/usr/bin/env python3
"""
Offline batch inference over recorded audio with MaaiBatch and a v3 model.

The whole recordings are scored in one pass (on GPU with device="cuda"); the
values are the same as those of the frame-by-frame stream (Maai). A v3 model
can also be listed in ``configs`` together with the Mimi models
(model_type="normal-ver2"), e.g.
    configs=[{"mode": "vap", "lang": "jp", "model_type": "normal-ver3", "size": "medium+", "label": "vap_v3"},
             {"mode": "bc", "lang": "jp"}]
"""

import os
import sys
import time

import numpy as np
import soundfile as sf

# For debugging purposes: import from the src directory without pip installing the package.
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../../src/')))

from maai import MaaiBatch

WAV_DIR = os.path.join(os.path.dirname(__file__), "../wav_sample")


def main():
    ch1, sr1 = sf.read(os.path.join(WAV_DIR, "jpn_inoue_16k.wav"), dtype="float32")
    ch2, sr2 = sf.read(os.path.join(WAV_DIR, "jpn_sumida_16k.wav"), dtype="float32")
    assert sr1 == sr2 == 16000, "MaaiBatch expects 16 kHz audio"

    batch = MaaiBatch(
        mode="vap",
        lang="jp",
        model_type="normal-ver3",
        size="medium+",
        device="cpu",   # "cuda" for GPU
    )

    t0 = time.perf_counter()
    result = batch.process(ch1, ch2)
    elapsed = time.perf_counter() - t0

    n = len(result["time_sec"])
    print(f"{len(ch1) / 16000:.1f} s of audio -> {n} frames in {elapsed:.1f} s")

    p_now = result["p_now"]  # (n, 2)
    print("p_now(speaker 2) > 0.8 at [s]:", np.round(result["time_sec"][p_now[:, 1] > 0.8][:10], 2))

    # Per-frame dicts in the same format as Maai.get_result()
    frames = MaaiBatch.to_frames(result)
    print(frames[0])


if __name__ == "__main__":
    main()
