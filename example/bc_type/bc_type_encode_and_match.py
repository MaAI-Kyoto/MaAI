"""
Encode backchannel audio clips into the 48-d interpretable latent space and
retrieve the best-matching backchannel clip for a predicted ``mode="bc_type"`` frame.

Usage:
    python example/bc_type/bc_type_encode_and_match.py \
        --bc_dir /path/to/your_backchannel_wavs \
        --local_encoder /path/to/bc_type_encoder_jp.pt
"""

import argparse

from maai import BackchannelEncoder, BackchannelLibrary


def main():
    parser = argparse.ArgumentParser(description="BackchannelEncoder + BackchannelLibrary demo")
    parser.add_argument("--bc_dir", type=str, required=True, help="Directory of backchannel .wav clips to index")
    parser.add_argument("--local_encoder", type=str, default=None, help="Optional local bc_type_encoder_jp.pt or full .pt")
    parser.add_argument("--save_lib", type=str, default="", help="Optional path to save indexed library (.pt)")
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--prosody_backend", type=str, default="auto", choices=["auto", "praat", "scipy"])
    args = parser.parse_args()

    encoder = BackchannelEncoder(
        lang="jp",
        local_model=args.local_encoder,
        device=args.device,
        prosody_backend=args.prosody_backend,
    )
    print(f"Loaded BackchannelEncoder (prosody_backend={encoder.prosody_backend})")

    lib = BackchannelLibrary(encoder=encoder)
    n_added = lib.add_directory(args.bc_dir)
    print(f"Indexed {n_added} backchannel clips from: {args.bc_dir}\n")

    for it in lib.items[:10]:
        ci = it["cluster_info"]
        print(
            f"  {it['key']:30s} -> {ci['code']} {ci['short_name_ja']} "
            f"({ci['pragmatic_role_ja']})"
        )

    if args.save_lib:
        lib.save(args.save_lib)
        print(f"\nSaved indexed library -> {args.save_lib}")

    # Example query: find the best clips for C3 (long-rising surprise/interest, e.g. ああ/へえ)
    print("\nTop-3 library clips matching C3 (長め・上昇調 / 感心・驚き):")
    for hit in lib.match(2, top_k=3):
        print(f"  score={hit['score']:.3f} | {hit['key']} ({hit['cluster_info']['label_ja']})")


if __name__ == "__main__":
    main()
