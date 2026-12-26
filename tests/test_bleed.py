"""Tests of the speaker-bleed removal (maai.bleed / MaaiInput.BleedCancel).

Two speakers' voices (example/wav_sample) are mixed with artificial bleed through known impulse
responses, following the schedule A only / B only / both. Checked:
  - ERLE (bleed reduction) of channel A in B-only segments >= 20 dB
  - correlation of channel A with the clean near-end voice in double-talk segments >= 0.95
for the real-time engine, the offline pipeline and the MaaiInput wrapper.

Run: python tests/test_bleed.py   (or pytest tests/test_bleed.py)
"""
import os
import sys
import tempfile

import numpy as np
import soundfile as sf
from scipy.signal import butter, fftconvolve, resample_poly, sosfilt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from maai import MaaiInput  # noqa: E402
from maai.bleed import BleedCanceller, StreamProcessor, process_files, process_pair  # noqa: E402
from maai.bleed.realtime.resample import StreamResampler  # noqa: E402

SR = 16000
WAV_A = os.path.join(ROOT, "example", "wav_sample", "jpn_inoue_16k.wav")
WAV_B = os.path.join(ROOT, "example", "wav_sample", "jpn_sumida_16k.wav")
_CACHE = {}


def rir(rng, delay, gain_db, t60=0.25, length=2400, sr=SR):
    h = np.zeros(length)
    t = np.arange(length - delay)
    tail = rng.standard_normal(length - delay) * 10 ** (-3 * t / (t60 * sr))
    tail[0] = 4.0  # direct sound
    h[delay:] = tail
    return h / np.sqrt(np.sum(h ** 2)) * 10 ** (gain_db / 20)


def build(dur=240, seed=0, sr=SR):
    """Synthetic two-speaker signals at ``sr``. Returns dict(mA, mB, sA, sB, lab, labels, seg, sr)."""
    key = (dur, seed, sr)
    if key in _CACHE:
        return _CACHE[key]
    rng = np.random.default_rng(seed)
    sA, _ = sf.read(WAV_A, frames=int(dur * SR))
    sB, _ = sf.read(WAV_B, frames=int(dur * SR))
    if sr != SR:
        g = np.gcd(sr, SR)
        sA = resample_poly(sA, sr // g, SR // g)
        sB = resample_poly(sB, sr // g, SR // g)
    n = min(len(sA), len(sB))
    sA, sB = sA[:n] / np.std(sA[:n]), sB[:n] / np.std(sB[:n])

    # For rates above 16 kHz, add band-limited high-frequency energy above 8 kHz (modulated by
    # each speaker's envelope) so tests also verify full-band preservation and bleed cancellation.
    if sr > SR:
        hi_lo, hi_hi = 8500.0, min(0.45 * sr, 18000.0)
        sos_hi = butter(4, [hi_lo, hi_hi], "bandpass", fs=sr, output="sos")
        env_sos = butter(2, 20.0, "lowpass", fs=sr, output="sos")
        for arr in (sA, sB):
            env = np.sqrt(np.maximum(sosfilt(env_sos, arr ** 2), 0.0))
            hf = sosfilt(sos_hi, rng.standard_normal(n))
            hf /= np.std(hf) + 1e-12
            arr += 0.25 * env * hf

    # schedule (10 s units): A only, B only, both, ...
    seg = 10 * sr
    labels = np.array(["A", "B", "AB", "B", "A", "AB"])
    lab = labels[(np.arange(n) // seg) % len(labels)]
    sA = sA * np.isin(lab, ["A", "AB"])
    sB = sB * np.isin(lab, ["B", "AB"])

    # weak room reverb on the own voice (lapel mics also pick up diffuse reverb)
    scale_sr = sr / SR
    rir_len = int(round(2400 * scale_sr))
    d_own = int(round(40 * scale_sr))
    d_b2a = int(round(72 * scale_sr))
    d_a2b = int(round(74 * scale_sr))
    own = lambda s_: s_ + fftconvolve(s_, rir(rng, d_own, -15.0, length=rir_len, sr=sr), mode="full")[:n]
    sA, sB = own(sA), own(sB)
    bleedA = fftconvolve(sB, rir(rng, d_b2a, -8.0, length=rir_len, sr=sr), mode="full")[:n]
    bleedB = fftconvolve(sA, rir(rng, d_a2b, -8.0, length=rir_len, sr=sr), mode="full")[:n]
    mA = sA + bleedA + 1e-3 * rng.standard_normal(n)
    mB = sB + bleedB + 1e-3 * rng.standard_normal(n)
    scale = 0.5 / max(np.abs(mA).max(), np.abs(mB).max())
    mA, mB, sA, sB = (v * scale for v in (mA, mB, sA, sB))
    _CACHE[key] = dict(mA=mA, mB=mB, sA=sA, sB=sB, lab=lab, labels=labels, seg=seg, sr=sr)
    return _CACHE[key]


def evaluate(sig, oA, burn_sec=60):
    mA, sA, lab, sr = sig["mA"], sig["sA"], sig["lab"], sig["sr"]
    n = len(mA)
    idx = np.arange(n) >= burn_sec * sr  # exclude the convergence period
    bonly, both = idx & (lab == "B"), idx & (lab == "AB")
    db = lambda num, den: 10 * np.log10(np.sum(num ** 2) / np.sum(den ** 2))
    res = dict(
        erle=db(mA[bonly], oA[bonly]),
        sdr_in=db(sA[both], mA[both] - sA[both]),
        sdr_out=db(sA[both], oA[both] - sA[both]),
        corr=np.corrcoef(oA[both], sA[both])[0, 1],
    )
    if sr > SR:
        sos_hi = butter(4, 8500.0, "highpass", fs=sr, output="sos")
        m_hi, s_hi, o_hi = (sosfilt(sos_hi, v) for v in (mA, sA, oA))
        res["hf_erle"] = db(m_hi[bonly], o_hi[bonly])
        res["hf_corr"] = np.corrcoef(o_hi[both], s_hi[both])[0, 1]
    return res


def stream(sp, x, chunk, rng=None):
    out = []
    i = 0
    while i < len(x):
        n = int(rng.integers(1, 2 * chunk)) if rng is not None else chunk
        out.append(sp.push(x[i:i + n]))
        i += n
    return np.concatenate(out, 0)


def _report(name, r):
    extra = f", >8.5kHz ERLE {r['hf_erle']:.1f} dB / corr {r['hf_corr']:.3f}" if "hf_erle" in r else ""
    print(f"[{name}] ERLE {r['erle']:.1f} dB, double-talk SDR {r['sdr_in']:.1f} -> {r['sdr_out']:.1f} dB, "
          f"corr {r['corr']:.3f}{extra}")


def test_resampler():
    rng = np.random.default_rng(0)
    x = rng.standard_normal((44100 * 2, 2))
    r = StreamResampler(44100, 16000, 2)
    out, i = [], 0
    while i < len(x):
        n = int(rng.integers(1, 882))
        out.append(r.process(x[i:i + n]))
        i += n
    y = np.concatenate(out, 0)
    ref = resample_poly(x, 160, 441, axis=0)
    d = int(round(r.delay_in_samples * 160 / 441))
    err = np.abs(y[d:len(ref)] - ref[: len(ref) - d]).max()
    print(f"[resampler] max err vs resample_poly: {err:.2e}")
    assert err < 1e-9


def test_realtime():
    sig = build()
    x = np.stack([sig["mA"], sig["mB"]], 1)
    sp = StreamProcessor(SR, hpf_hz=0)
    y = stream(sp, x, 160)
    k = sp.engine.latency
    oA = np.concatenate([y[k:, 0], np.zeros(k)])
    r = evaluate(sig, oA)
    _report(f"realtime, latency {1000 * k / SR:.0f} ms", r)
    assert r["erle"] >= 20 and r["corr"] >= 0.95

    # the output must not depend on the chunk size
    sp2 = StreamProcessor(SR, hpf_hz=0)
    y2 = stream(sp2, x[: SR * 30], 160, np.random.default_rng(1))
    diff = np.abs(y[:len(y2)] - y2).max()
    print(f"[realtime] chunk-size invariance max diff: {diff:.2e}")
    assert diff < 1e-9


def test_offline():
    sig = build()
    oA, oB, log = process_pair(sig["mA"], sig["mB"], SR, hpf_hz=0)
    r = evaluate(sig, oA.astype(np.float64))
    _report("offline", r)
    assert r["erle"] >= 20 and r["corr"] >= 0.95


def test_bleed_cancel_input():
    sig = build()
    x = np.stack([sig["mA"], sig["mB"]], 1)[: SR * 20]
    F = MaaiInput.Base.FRAME_SIZE

    # Reference: BleedCanceller directly (with the same causal HPF as StreamProcessor)
    sp = StreamProcessor(SR)
    ref = stream(sp, x, 256)

    # Two mono Chunk sources with different chunk sizes -> BleedCancel -> get_channel(0/1)
    c1, c2 = MaaiInput.Chunk(), MaaiInput.Chunk()
    bc = MaaiInput.BleedCancel(c1, c2)
    ch1, ch2 = bc.get_channel(0), bc.get_channel(1)
    q1, q2 = ch1.subscribe(), ch2.subscribe()
    bc.start()
    for i in range(0, len(x), F):
        c1.put_chunk(x[i:i + F, 0])
    for i in range(0, len(x), 400):
        c2.put_chunk(x[i:i + 400, 1])
    n_frames = (len(ref) // F) - 1
    out1 = np.array([ch1.get_audio_data(q1) for _ in range(n_frames)]).reshape(-1)
    out2 = np.array([ch2.get_audio_data(q2) for _ in range(n_frames)]).reshape(-1)
    n = len(out1)
    diff = max(np.abs(out1 - ref[:n, 0]).max(), np.abs(out2 - ref[:n, 1]).max())
    print(f"[BleedCancel] max diff vs StreamProcessor: {diff:.2e}, latency {bc.latency_ms:.1f} ms")
    assert diff < 1e-9

    # Disabled output = raw input delayed by the engine latency, enabled again = processed
    bc2 = MaaiInput.BleedCancel(MaaiInput.Chunk(), MaaiInput.Chunk())
    lat = bc2._engine.latency
    half = (len(x) // 2 // F) * F
    frames = []
    for i in range(0, half, F):
        frames += bc2._feed(x[i:i + F])
    bc2.set_enabled(False)
    for i in range(half, len(x), F):
        frames += bc2._feed(x[i:i + F])
    on = np.concatenate([f["output"] for f in frames if f["enabled"]])
    off = np.concatenate([f["output"] for f in frames if not f["enabled"]])
    clean = np.concatenate([f["clean"] for f in frames])
    assert np.abs(on - ref[:len(on)]).max() < 1e-9
    assert np.abs(clean - ref[:len(clean)]).max() < 1e-9
    raw_delayed = np.concatenate([np.zeros((lat, 2)), x])[len(on):len(on) + len(off)]
    assert np.abs(off - raw_delayed).max() < 1e-12
    print("[BleedCancel] on/off switching OK")


def test_high_sample_rates():
    for sr, exp_block, exp_margin in ((24000, 384, 48), (48000, 768, 96)):
        eng = BleedCanceller(sr=sr)
        assert eng.block == exp_block and eng.p["margin"] == exp_margin
        assert abs(1000 * eng.latency / sr - 28.0) < 1e-9

        sig = build(dur=90, seed=0, sr=sr)
        x = np.stack([sig["mA"], sig["mB"]], 1)

        # Real-time native processing at 24 kHz / 48 kHz (sr=None keeps sr_in)
        sp = StreamProcessor(sr, sr=None, hpf_hz=0)
        assert sp.down.passthrough and sp.up.passthrough and sp.out_sr == sr
        chunk = sr // 100  # 10 ms
        y = stream(sp, x, chunk)
        k = sp.engine.latency
        oA = np.concatenate([y[k:, 0], np.zeros(k)])
        r = evaluate(sig, oA, burn_sec=30)
        _report(f"realtime {sr // 1000}kHz, latency {1000 * k / sr:.0f} ms", r)
        assert r["erle"] >= 20 and r["corr"] >= 0.95
        assert r["hf_erle"] >= 15 and r["hf_corr"] >= 0.90

        # Offline native processing + WAV file I/O
        oA_off, oB_off, log = process_pair(sig["mA"], sig["mB"], sr, sr=sr, hpf_hz=0)
        assert log["params"]["sr"] == sr and log["params"]["block"] == exp_block
        r_off = evaluate(sig, oA_off.astype(np.float64), burn_sec=30)
        _report(f"offline {sr // 1000}kHz", r_off)
        assert r_off["erle"] >= 20 and r_off["corr"] >= 0.95
        assert r_off["hf_erle"] >= 15 and r_off["hf_corr"] >= 0.90

        # process_files writes WAVs at the requested sample rate
        with tempfile.TemporaryDirectory() as td:
            in_path = os.path.join(td, f"in_{sr}.wav")
            sf.write(in_path, x[: sr * 5].astype(np.float32), sr, subtype="PCM_16")
            paths = process_files(stereo=in_path, out_dir=td, sr=sr)
            assert sf.info(paths["s1"]).samplerate == sr
            assert sf.info(paths["stereo"]).samplerate == sr

        # MaaiInput.BleedCancel at 24 kHz / 48 kHz matches StreamProcessor
        x_short = x[: sr * 10]
        sp_ref = StreamProcessor(sr, sr=sr)
        ref = stream(sp_ref, x_short, exp_block)
        c1, c2 = MaaiInput.Chunk(), MaaiInput.Chunk()
        bc = MaaiInput.BleedCancel(c1, c2, sr=sr)
        assert bc.SAMPLING_RATE == sr and bc.FRAME_SIZE == sr // 100
        assert abs(bc.latency_ms - 44.0) < 1e-9
        F = bc.FRAME_SIZE
        ch1, ch2 = bc.get_channel(0), bc.get_channel(1)
        q1, q2 = ch1.subscribe(), ch2.subscribe()
        bc.start()
        for i in range(0, len(x_short), F):
            c1.put_chunk(x_short[i:i + F, 0])
            c2.put_chunk(x_short[i:i + F, 1])
        n_frames = (len(ref) // F) - 1
        out1 = np.array([ch1.get_audio_data(q1) for _ in range(n_frames)]).reshape(-1)
        out2 = np.array([ch2.get_audio_data(q2) for _ in range(n_frames)]).reshape(-1)
        n = len(out1)
        diff = max(np.abs(out1 - ref[:n, 0]).max(), np.abs(out2 - ref[:n, 1]).max())
        print(f"[BleedCancel {sr // 1000}kHz] max diff vs StreamProcessor: {diff:.2e}, latency {bc.latency_ms:.1f} ms")
        assert diff < 1e-9


def test_challenging_conditions():
    """Verify high-precision separation under strong bleed + gain asymmetry, cold start, and speaker movement."""
    rng = np.random.default_rng(7)
    dur = 80
    sA, _ = sf.read(WAV_A, frames=dur * SR)
    sB, _ = sf.read(WAV_B, frames=dur * SR)
    n = min(len(sA), len(sB))
    # Shift sB by 25 s so the two channels from the same dialogue actually overlap during "AB" segments
    sB = np.roll(sB[:n], 25 * SR)
    sA, sB = sA[:n] / np.std(sA[:n]), sB / np.std(sB)

    seg = 8 * SR
    # t = 0..32 s: initial geometry; t = 32 s: acoustic path shift, followed by solo B and solo A
    # segments (32..64 s) so both directions observe and track the new path before double-talk (64..80 s).
    labels = np.array(["A", "B", "AB", "B", "B", "A", "B", "A", "B", "AB"])
    lab = labels[(np.arange(n) // seg) % len(labels)]
    sA = sA * np.isin(lab, ["A", "AB"])
    sB = sB * np.isin(lab, ["B", "AB"])

    own = lambda s_, d: s_ + fftconvolve(s_, rir(rng, d, -15.0, length=2800), mode="full")[:n]
    sA, sB = own(sA, 38), own(sB, 41)

    # Strong close-mic bleed (-4.5 dB) + +3 dB hardware gain mismatch on mic A + mid-session path shift at t=32 s
    mid = 32 * SR
    cf = int(0.15 * SR)
    w2 = np.zeros(n)
    w2[mid - cf:mid + cf] = np.linspace(0, 1, 2 * cf)
    w2[mid + cf:] = 1.0
    w1 = 1.0 - w2
    bleedA = (w1 * fftconvolve(sB, rir(rng, 58, -4.5, length=2800), mode="full")[:n]
              + w2 * fftconvolve(sB, rir(rng, 63, -4.5, length=2800), mode="full")[:n])
    bleedB = (w1 * fftconvolve(sA, rir(rng, 60, -4.5, length=2800), mode="full")[:n]
              + w2 * fftconvolve(sA, rir(rng, 65, -4.5, length=2800), mode="full")[:n])

    gain_a = 10.0 ** (3.0 / 20.0)
    sA_g = sA * gain_a
    mA = sA_g + bleedA * gain_a + 1e-3 * rng.standard_normal(n)
    mB = sB + bleedB + 1e-3 * rng.standard_normal(n)
    scale = 0.5 / max(np.abs(mA).max(), np.abs(mB).max())
    sig = dict(mA=mA * scale, mB=mB * scale, sA=sA_g * scale, sB=sB * scale, lab=lab, sr=SR)

    # Real-time: adapts despite -1.5 dB effective bleed-to-ref ratio and tracks the t=32 s path change
    x = np.stack([sig["mA"], sig["mB"]], 1)
    sp = StreamProcessor(SR, hpf_hz=0)
    y = stream(sp, x, 256)
    k = sp.engine.latency
    oA_rt = np.concatenate([y[k:, 0], np.zeros(k)])
    r_rt = evaluate(sig, oA_rt, burn_sec=56)
    _report("realtime strong-asym+move", r_rt)
    assert r_rt["erle"] >= 25.0 and (r_rt["sdr_out"] - r_rt["sdr_in"]) >= 10.0 and r_rt["corr"] >= 0.98

    # Offline: pre-warmed from t=0 (burn_sec=0!) on strong asymmetric bleed (stationary geometry)
    bleedA0 = fftconvolve(sB, rir(rng, 58, -4.5, length=2800), mode="full")[:n]
    bleedB0 = fftconvolve(sA, rir(rng, 60, -4.5, length=2800), mode="full")[:n]
    mA0 = (sA_g + bleedA0 * gain_a + 1e-3 * rng.standard_normal(n)) * scale
    mB0 = (sB + bleedB0 + 1e-3 * rng.standard_normal(n)) * scale
    sig0 = dict(mA=mA0, mB=mB0, sA=sA_g * scale, sB=sB * scale, lab=lab, sr=SR)
    oA_off, _, _ = process_pair(sig0["mA"], sig0["mB"], SR, hpf_hz=0)
    r_off = evaluate(sig0, oA_off.astype(np.float64), burn_sec=0)
    _report("offline strong-asym (from t=0)", r_off)
    assert r_off["erle"] >= 25.0 and (r_off["sdr_out"] - r_off["sdr_in"]) >= 12.0 and r_off["corr"] >= 0.98


if __name__ == "__main__":
    test_resampler()
    test_realtime()
    test_offline()
    test_bleed_cancel_input()
    test_high_sample_rates()
    test_challenging_conditions()
    print("PASS")
