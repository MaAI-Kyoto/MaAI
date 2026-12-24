"""
Real-time backchannel timing & interpretable latent type prediction with 1 mic input.

Defaults to MaAI v3 (`model_type="ver3"`, `size="medium+"`). Also supports
`size="small"` (CPC), `size="medium"` (Mimi all 9 layers), and v2 (`model_type="normal-ver2"`).
Pass `--local_model /path/to/vap_bc_type_v3_mediump_jp.pt` to test a local checkpoint.
"""

import argparse

from maai import Maai, MaaiInput, MaaiOutput


def main():
    parser = argparse.ArgumentParser(description="Real-time VAP-BC-Type demo with microphone input")
    parser.add_argument("--model_type", type=str, default="ver3", choices=["ver3", "normal-ver2"])
    parser.add_argument("--size", type=str, default="medium+", choices=["small", "medium", "medium+"])
    parser.add_argument("--local_model", type=str, default=None, help="Optional local .pt checkpoint path")
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--no_onnx", action="store_true", help="Use PyTorch Mimi instead of ONNX Mimi (v2 only)")
    parser.add_argument("--threshold", type=float, default=0.5, help="Timing threshold for printing semantic trigger")
    args = parser.parse_args()

    mic = MaaiInput.Mic()
    zero = MaaiInput.Zero()
    output = MaaiOutput.ConsoleBar()

    maai = Maai(
        mode="bc_type",
        lang="jp",
        frame_rate=12.5,
        context_len_sec=20,
        audio_ch1=mic,
        audio_ch2=zero,
        device=args.device,
        model_type=args.model_type,
        size=args.size if args.model_type == "ver3" else None,
        use_mimi_onnx=not args.no_onnx,
        mimi_onnx_precision="fp32",
        local_model=args.local_model,
    )

    maai.start()
    try:
        while True:
            result = maai.get_result()
            output.update(result)
            info = maai.interpret_bc_type(result, top_k=2, timing_threshold=args.threshold)
            if info["should_backchannel"]:
                print(
                    f"[BC Trigger] p_bc={info['p_bc']:.2f} -> "
                    f"{info['predicted_code']} {info['short_name_ja']} "
                    f"({info['pragmatic_role_ja']})  例: {'/'.join(info['top_words'][:3])}"
                )
    except KeyboardInterrupt:
        print("Ending the test script.")
    finally:
        maai.stop()


if __name__ == "__main__":
    main()
