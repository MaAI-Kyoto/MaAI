<h1>
<p align="center">
Turn-Taking (VAP) Models v3
</p>
</h1>
<p align="center">
README: <a href="vap_v3.md">English </a> | <a href="vap_v3_JP.md">Japanese (日本語) </a>
</p>

The v3 models predict **the near-future voice activity of the two speakers** (the same outputs as the [VAP model](vap.md)),
with four sizes that trade speed for accuracy. They mix every layer of frozen speech encoders and look at the last
30 s of the conversation.

| `size` | Encoder | Runs on | Time per 80 ms frame (reference) |
|---|---|---|---|
| `"small"` | CPC | CPU | about 7 ms |
| `"medium"` | Mimi | CPU | about 22 ms |
| `"medium+"` | Mimi + Nemotron | CPU | about 60 ms (Nemotron in 8 bit) |
| `"large"` | a streaming speech LLM (Voxtral Mini 4B Realtime) | GPU | about 57 ms |

CPU times: one `Maai.process` call with 8 CPU cores; they depend on the machine.

- Set `mode="vap"`, `model_type="normal-ver3"` and `size` in the `Maai` class.
- The input is 16 kHz audio, 2-channel (two speakers).
- `lang`: `"jp"`, `"jp_kyoto"` or `"en"`. `mc=True` (default) selects the noise-robust model when there is one.
- v3 models run at 12.5 Hz with a 30 s context; `frame_rate` and `context_len_sec` are not used.

<br>

## Quick Start

```python
from maai import Maai, MaaiInput

wav1 = MaaiInput.Wav(wav_file_path="path_to_your_user_wav_file")
wav2 = MaaiInput.Wav(wav_file_path="path_to_your_system_wav_file")

maai = Maai(
    mode="vap",
    lang="jp",
    model_type="normal-ver3",
    size="medium",
    audio_ch1=wav1,
    audio_ch2=wav2,
    device="cpu",
)
maai.start()

while True:
    result = maai.get_result()
    print(result["p_now"])     # [float, float]
    print(result["p_future"])  # [float, float]
```

`size="large"` needs a GPU (`device="cuda"`).

### Recorded audio (batch)

`MaaiBatch` scores whole recordings in one pass (CPU or GPU). The values are those of the stream above.

```python
from maai import MaaiBatch

batch = MaaiBatch(mode="vap", lang="jp", model_type="normal-ver3", size="medium+", device="cuda")
result = batch.process(wav_ch1, wav_ch2)    # 16 kHz float32 arrays
result["p_now"]      # (n_frames, 2)
result["time_sec"]   # time of each prediction
```

### With other models

v3 models can be listed in `MaaiMultiple` and `MaaiBatch` `configs` with `"model_type": "normal-ver3"` and `"size"`. They
keep their own encoders, and run at 12.5 Hz, so they combine with the Mimi models (`model_type="normal-ver2"`):

```python
from maai import MaaiMultiple

maai = MaaiMultiple(
    configs=[
        {"mode": "vap", "lang": "jp", "model_type": "normal-ver3", "size": "medium", "label": "vap_v3"},
        {"mode": "bc", "lang": "jp"},
    ],
    audio_ch1=mic1, audio_ch2=mic2,
    frame_rate=12.5, model_type="normal-ver2",
)
```

<br>

## Accuracy

Turn-taking prediction on held-out test conversations that none of the compared models was trained on:
Japanese, 273 conversations (online and face-to-face dialogue); English, 274 conversations (Switchboard and English
online dialogue). The scores are AUCs of three turn-taking events, as in the VAP evaluation:

- **Hold / shift**: at a mutual silence, does the other speaker take the turn or does the same speaker continue?
- **Overlap**: when a speaker starts talking over the current speaker (an overlap of 0.5 s or more), does the
  newcomer keep the floor (a turn shift) or back off (a backchannel)? Scored over the first 0.5 s of the overlap.
- **Shift prediction**: in the speech just before a silence, will the turn shift?

"Mean" is the average of the three. "Noisy" is the same test with noise (SNR 0 to 20 dB) and, with probability
0.5, reverberation added to each channel; the noise-robust `mc` models are meant for this condition. The best value
in each column is in bold.

**Japanese (`lang="jp"`)**, compared with the current `jp` models:

| Model | Mean | Hold / shift | Overlap | Shift prediction | Noisy: mean |
|---|---|---|---|---|---|
| current `normal-ver2` (Mimi) | 0.879 | 0.956 | 0.755 | 0.926 | 0.779 |
| current `normal-ver2` (Mimi), mc | 0.879 | 0.955 | 0.754 | 0.927 | 0.850 |
| current `normal` (CPC, 10 Hz) | 0.860 | 0.947 | 0.720 | 0.914 | 0.715 |
| current `normal` (CPC, 10 Hz), mc | 0.861 | 0.948 | 0.722 | 0.913 | 0.816 |
| v3 small | 0.892 | 0.965 | 0.775 | 0.936 | 0.747 |
| v3 small, mc | 0.894 | 0.966 | 0.778 | 0.937 | 0.870 |
| v3 medium | 0.901 | 0.972 | 0.785 | 0.946 | 0.835 |
| v3 medium, mc | 0.900 | 0.969 | 0.786 | 0.945 | 0.884 |
| v3 medium+ | 0.906 | 0.975 | 0.792 | 0.952 | 0.861 |
| v3 medium+, mc | 0.906 | 0.974 | 0.793 | 0.952 | **0.894** |
| v3 large | **0.913** | **0.978** | **0.799** | **0.960** | 0.892 |

**Japanese, Kyoto data only (`lang="jp_kyoto"`, MIT)**, compared with the current `jp_kyoto` models:

| Model | Mean | Hold / shift | Overlap | Shift prediction | Noisy: mean |
|---|---|---|---|---|---|
| current `normal-ver2` (Mimi) | 0.868 | 0.944 | 0.758 | 0.902 | 0.763 |
| current `normal-ver2` (Mimi), mc | 0.872 | 0.952 | 0.754 | 0.908 | 0.843 |
| current `normal` (CPC, 10 Hz) | 0.840 | 0.929 | 0.710 | 0.880 | 0.668 |
| current `normal` (CPC, 10 Hz), mc | 0.844 | 0.936 | 0.710 | 0.887 | 0.798 |
| v3 small | 0.872 | 0.940 | 0.771 | 0.905 | 0.711 |
| v3 small, mc | 0.876 | 0.944 | 0.771 | 0.911 | 0.852 |
| v3 medium | 0.888 | 0.957 | 0.781 | 0.926 | 0.823 |
| v3 medium, mc | 0.885 | 0.953 | 0.780 | 0.923 | 0.868 |
| v3 medium+ | 0.894 | 0.962 | 0.787 | 0.932 | 0.858 |
| v3 medium+, mc | 0.894 | 0.963 | 0.787 | 0.934 | 0.880 |
| v3 large | **0.907** | **0.971** | **0.794** | **0.954** | **0.885** |

**English (`lang="en"`)**, compared with the current `en` Mimi models (v3 small is still being trained):

| Model | Mean | Hold / shift | Overlap | Shift prediction | Noisy: mean |
|---|---|---|---|---|---|
| current `normal-ver2` (Mimi) | 0.836 | 0.951 | 0.696 | 0.861 | 0.717 |
| current `normal-ver2` (Mimi), mc | 0.831 | 0.947 | 0.694 | 0.851 | 0.778 |
| v3 medium | 0.868 | 0.966 | 0.724 | 0.913 | 0.779 |
| v3 medium+ | 0.878 | 0.972 | 0.731 | 0.931 | 0.816 |
| v3 medium+, mc | 0.878 | 0.972 | 0.732 | 0.931 | **0.865** |
| v3 large | **0.888** | **0.976** | **0.737** | **0.951** | 0.855 |

The v3 scores above are from whole-recording inference; streaming with `Maai` gives the same values up to float
rounding. With the default 8-bit Nemotron graph on the CPU, medium+ (Japanese) scores 0.906 as with FP32 (a change of
0.00004).

<br>

## Outputs

The same as the [VAP model](vap.md): `p_now`, `p_future`, `vad` and, with `return_p_bins=True`, `p_bins`,
`p_bins_now`, `p_bins_future`. The first result comes after the first 80 ms frame. The models with Mimi or
Nemotron delay their input by 5 ms inside, so a prediction never uses audio after the end of its frame.

<br>

## Settings

| Argument | Applies to | Meaning |
|---|---|---|
| `mimi_onnx_cpu_intra_threads`, `mimi_onnx_cpu_inter_threads`, `mimi_onnx_allow_spinning` | medium, medium+ | as for the Mimi models (the v3 Mimi graph returns every layer; FP32) |
| `mimi_onnx_fp32_path`, `mimi_onnx_fp32_meta_path` | medium, medium+ | a local copy of `continuous_mimi_alllayers_b2_fp32.onnx` / `.json` |
| `nemotron_onnx_precision` | medium+ | like `mimi_onnx_precision`: `"nb8"` (weight products in 8 bit, about 2x faster; CPU only, the default on CPU), `"fp32"` (the default on CUDA), or `"torch"` |
| `nemotron_onnx_cpu_intra_threads` | medium+ | ONNX CPU threads of the Nemotron graph (default 4) |
| `nemotron_onnx_dir` | medium+ | a local copy of the Nemotron model folder of `maai-kyoto/nemotron-streaming-onnx` |
| `cache_dir`, `force_download` | all | as for the other models |

With `device="cuda"` everything runs on the GPU in FP32 (the Mimi and Nemotron graphs with the CUDA execution provider), as for the Mimi models; the 8-bit Nemotron graph is for the CPU. As for the Mimi models, ONNX Runtime's CUDA defaults apply (TF32 matrix products on recent GPUs), so the values differ slightly (about 1e-3) from those on the CPU.

<br>

## Files

The v3 checkpoints (`vap_v3_<size>[_mc]_<lang>.pt` in `maai-kyoto/vap_<lang>`) do not contain the encoders. They
are downloaded from their sources on first use:

| Encoder | Source | License |
|---|---|---|
| CPC | [CPC_audio](https://github.com/facebookresearch/CPC_audio) (LibriLight 60k) | see the original repository |
| Mimi | [maai-kyoto/continuous-mimi-onnx](https://huggingface.co/maai-kyoto/continuous-mimi-onnx) (from [kyutai/mimi](https://huggingface.co/kyutai/mimi)); `kyutai/mimi` for batch inference | CC BY 4.0 |
| Nemotron | [maai-kyoto/nemotron-streaming-onnx](https://huggingface.co/maai-kyoto/nemotron-streaming-onnx) (from [nvidia/nemotron-3.5-asr-streaming-0.6b](https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b) for Japanese, [nvidia/nemotron-speech-streaming-en-0.6b](https://huggingface.co/nvidia/nemotron-speech-streaming-en-0.6b) for English); the original weights for batch inference | OpenMDW-1.1 / NVIDIA Open Model License |
| large | [mistralai/Voxtral-Mini-4B-Realtime-2602](https://huggingface.co/mistralai/Voxtral-Mini-4B-Realtime-2602) (about 9 GB) | Apache 2.0 |

`size="large"` needs `transformers` with `VoxtralRealtimeForConditionalGeneration` (5.5.3 works).
