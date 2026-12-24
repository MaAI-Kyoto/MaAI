"""
Offline batch inference for backchannel timing & latent type prediction on two WAV files.

Demonstrates ``MaaiBatch(mode="bc_type")`` and semantic cluster interpretation.
"""

import argparse
import os

import soundfile as sf

from maai import MaaiBatch


def load_mono_16k(path: str):
    wav, sr = sf.read(path, dtype="float32")
    if wav.ndim > 1:
        wav = wav[:, 0]
    if sr != 16000:
        raise ValueError(f"Expected 16kHz wav, got {sr}Hz: {path}")
    return wav


def main():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    parser = argparse.ArgumentParser(description="Offline MaaiBatch bc_type demo")
    parser.add_argument("--wav_user", type=str, default=os.path.join(root, "wav_sample", "jpn_inoue_16k.wav"))
    parser.add_argument("--wav_sys", type=str, default=os.path.join(root, "wav_sample", "jpn_sumida_16k.wav"))
    parser.add_argument("--model_type", type=str, default="ver3", choices=["ver3", "normal-ver2"])
    parser.add_argument("--size", type=str, default="medium+", choices=["small", "medium", "medium+"])
    parser.add_argument("--local_model", type=str, default=None, help="Optional local .pt checkpoint path")
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--threshold", type=float, default=0.5)
    args = parser.parse_args()

    w_user = load_mono_16k(args.wav_user)
    w_sys = load_mono_16k(args.wav_sys)

    batch = MaaiBatch(
        mode="bc_type",
        lang="jp",
        frame_rate=12.5,
        context_len_sec=20,
        device=args.device,
        model_type=args.model_type,
        size=args.size if args.model_type == "ver3" else None,
        local_model=args.local_model,
    )

    out = batch.process(w_user, w_sys)
    frames = MaaiBatch.to_frames(out)

    print(f"Processed {len(frames)} frames ({out['time_sec'][-1]:.2f}s). Detected BC triggers (p_bc >= {args.threshold}):")
    in_event = False
    for fr in frames:
        info = batch.interpret_bc_type(fr, top_k=2, timing_threshold=args.threshold)
        if info["should_backchannel"] and not in_event:
            in_event = True
            top2_str = ", ".join(f"{c['code']}({c['probability']*100:.0f}%)" for c in info["top_k"])
            print(
                f"  t={fr['time_sec']:6.2f}s | p_bc={info['p_bc']:.2f} | "
                f"{info['predicted_code']} {info['short_name_ja']} "
                f"[{info['pragmatic_role_ja']}] | Top-2: {top2_str} | 例: {'/'.join(info['top_words'][:3])}"
            )
        elif not info["should_backchannel"]:
            in_event = False


if __name__ == "__main__":
    main()
