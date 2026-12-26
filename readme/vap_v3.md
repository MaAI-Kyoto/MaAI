<h1>
<p align="center">
Turn-Taking (VAP) Models v3
</p>
</h1>
<p align="center">
README: <a href="vap_v3.md">English </a> | <a href="vap_v3_JP.md">Japanese (日本語) </a>
</p>

Like the [VAP model](vap.md), this model predicts **the near-future voice activity of the speakers**.
It combines all layers of frozen speech encoders with learned weights and predicts from a 30 s context. Four sizes are available to trade speed for accuracy.

- Set `mode="vap"` and `model_type="ver3"` in the `Maai` class, and choose a model with `size` (see [Model Selection](#model-selection)).
- The input is 16kHz 2-channel audio (two speakers).
- With `mc=True` (default), the noise-robust model is used. If there is no noise-robust model, the standard model is used.
- v3 models run at 12.5 Hz with a 30 s context. `frame_rate` and `context_len_sec` are set automatically.

<br>

## Quick Start

```python
from maai import Maai, MaaiInput

wav1 = MaaiInput.Wav(wav_file_path="path_to_your_user_wav_file")
wav2 = MaaiInput.Wav(wav_file_path="path_to_your_system_wav_file")

maai = Maai(
    mode="vap",
    lang="jp",
    model_type="ver3",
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

### Batch inference (recorded audio)

[`MaaiBatch`](batch.md) processes whole recordings at once (on CPU or GPU). The outputs are the same as those of the streaming inference above.

```python
from maai import MaaiBatch

batch = MaaiBatch(mode="vap", lang="jp", model_type="ver3", size="medium+", device="cuda")
result = batch.process(wav_ch1, wav_ch2)    # 16kHz float32 arrays
result["p_now"]      # (n_frames, 2)
result["time_sec"]   # time of each prediction (s)
```

### Running multiple models

v3 models can run together with other models by adding `"model_type": "ver3"` and `"size"` to the `configs` of [`MaaiMultiple`](multiple.md) and [`MaaiBatch`](batch.md).
Because v3 models use their own encoders and run at 12.5 Hz, they can be combined with the Mimi encoder models (`model_type="normal-ver2"`).

```python
from maai import MaaiMultiple

maai = MaaiMultiple(
    configs=[
        {"mode": "vap", "lang": "jp", "model_type": "ver3", "size": "medium", "label": "vap_v3"},
        {"mode": "bc", "lang": "jp"},
    ],
    audio_ch1=mic1, audio_ch2=mic2,
    frame_rate=12.5, model_type="normal-ver2",
)
```

<br>

## Model Selection

Choose one of four models with `size`.

| `size` | Encoder | Runs on | Processing time per 80 ms frame (reference) |
| --- | --- | --- | --- |
| `"small"` | CPC | CPU | about 7 ms |
| `"medium"` | Mimi | CPU | about 22 ms |
| `"medium+"` | Mimi + Nemotron | CPU | about 60 ms (Nemotron in 8 bit) |
| `"large"` | a streaming speech LLM (Voxtral Mini 4B Realtime) | GPU | about 57 ms |

- CPU times are for one `Maai.process` call on 8 CPU cores. They depend on your computing environment.
- `"large"` has no noise-robust model; the standard model is used even with `mc=True`.

<br>

## Supported Languages

<table>
<thead>
<tr>
<th rowspan="2" align="left">Language</th>
<th rowspan="2" align="left"><code>lang</code></th>
<th colspan="2"><code>"small"</code></th>
<th colspan="2"><code>"medium"</code></th>
<th colspan="2"><code>"medium+"</code></th>
<th><code>"large"</code></th>
</tr>
<tr>
<th>Standard</th>
<th>Noise-robust</th>
<th>Standard</th>
<th>Noise-robust</th>
<th>Standard</th>
<th>Noise-robust</th>
<th>Standard</th>
</tr>
</thead>
<tbody>
<tr>
<td rowspan="2"><b>Japanese</b></td>
<td><code>jp</code></td>
<td align="center">✅</td>
<td align="center">✅</td>
<td align="center">✅</td>
<td align="center">✅</td>
<td align="center">✅</td>
<td align="center">✅</td>
<td align="center">✅</td>
</tr>
<tr>
<td><code>jp_kyoto</code> <sub>MIT</sub></td>
<td align="center">✅</td>
<td align="center">✅</td>
<td align="center">✅</td>
<td align="center">✅</td>
<td align="center">✅</td>
<td align="center">✅</td>
<td align="center">✅</td>
</tr>
<tr>
<td><b>English</b></td>
<td><code>en</code></td>
<td align="center">✅</td>
<td align="center">✅</td>
<td align="center">✅</td>
<td align="center">✅</td>
<td align="center">✅</td>
<td align="center">✅</td>
<td align="center">✅</td>
</tr>
</tbody>
</table>

✅ available ／ <sub>MIT</sub> released under the MIT license

<br>

## Accuracy

We evaluated turn-taking prediction on test conversations that were not used to train any of the compared models:
273 Japanese conversations (online conversations and face-to-face dialogue) and 274 English conversations (Switchboard and English online conversations).
The scores are AUCs for three types of events, as in the VAP evaluation:

- **Hold / shift**: at a mutual silence, does the other speaker start talking (shift) or does the same speaker continue (hold)?
- **Overlap**: when a speaker starts talking over the current speaker (an overlap of 0.5 s or more), does the
  newcomer keep the floor (shift) or back off (backchannel)? Scored over the first 0.5 s of the overlap.
- **Shift prediction**: during the speech just before a silence, will the turn shift after it?

"Mean" is the average of the three AUCs. "Noisy" is the same test set with noise (SNR 0 to 20 dB) added to each
channel and, with probability 0.5, reverberation. The noise-robust models (mc) are intended for this condition. The best value in each column is shown in bold.

### Japanese (`lang="jp"`)

| Model | Mean | Hold / shift | Overlap | Shift prediction | Noisy: mean |
| --- | --- | --- | --- | --- | --- |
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

### Japanese (`lang="jp_kyoto"`, MIT)

| Model | Mean | Hold / shift | Overlap | Shift prediction | Noisy: mean |
| --- | --- | --- | --- | --- | --- |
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

### English (`lang="en"`)

| Model | Mean | Hold / shift | Overlap | Shift prediction | Noisy: mean |
| --- | --- | --- | --- | --- | --- |
| current `normal-ver2` (Mimi) | 0.836 | 0.951 | 0.696 | 0.861 | 0.717 |
| current `normal-ver2` (Mimi), mc | 0.831 | 0.947 | 0.694 | 0.851 | 0.778 |
| v3 small | 0.851 | 0.959 | 0.710 | 0.884 | 0.732 |
| v3 small, mc | 0.852 | 0.960 | 0.709 | 0.888 | 0.822 |
| v3 medium | 0.868 | 0.966 | 0.724 | 0.913 | 0.779 |
| v3 medium, mc | 0.870 | 0.967 | 0.728 | 0.916 | 0.846 |
| v3 medium+ | 0.878 | 0.972 | 0.731 | 0.931 | 0.816 |
| v3 medium+, mc | 0.878 | 0.972 | 0.732 | 0.931 | **0.865** |
| v3 large | **0.888** | **0.976** | **0.737** | **0.951** | 0.855 |

- "current" means the existing models released for the same `lang`.
- The v3 scores were computed with batch inference. Streaming inference with `Maai` gives the same values up to floating-point rounding.
- With the default 8-bit Nemotron on the CPU, the mean of medium+ (Japanese) is 0.906, the same as with FP32 (a difference of 0.00004).

<br>

## Output

The keys are the same as those of the 2-channel [VAP model](vap.md#output), but v3 models predict over different time ranges (bins).

| Key | Description |
| --- | --- |
| `p_now` | `[float, float]`: probability that each speaker holds the floor in the next 0–720 ms |
| `p_future` | `[float, float]`: the same for 720–2400 ms ahead |
| `vad` | `[float, float]`: voice activity probability of each channel at the current frame |

- With `return_p_bins=True`, `p_bins` (voice activity probabilities for four bins: 0–240, 240–720, 720–1440 and 1440–2400 ms) and `p_bins_now` / `p_bins_future` (averages over the ranges of `p_now` / `p_future`) are also returned.
- The first result is output after the first 80 ms frame.
- Models with Mimi or Nemotron delay their input internally by 5 ms, so a prediction never uses audio from after the end of its frame.

<br>

## Parameters

| Parameter | Applies to | Description |
| --- | --- | --- |
| `mimi_onnx_cpu_intra_threads`, `mimi_onnx_cpu_inter_threads`, `mimi_onnx_allow_spinning` | medium, medium+ | same as for the Mimi encoder models (the v3 Mimi graph is FP32 and returns every layer) |
| `mimi_onnx_fp32_path`, `mimi_onnx_fp32_meta_path` | medium, medium+ | path to a local copy of `continuous_mimi_alllayers_b2_fp32.onnx` / `.json` |
| `nemotron_onnx_precision` | medium+ | same as `mimi_onnx_precision`: `"nb8"` (weight products in 8 bit, about 2x faster; CPU only, the default on CPU), `"fp32"` (the default on CUDA), or `"torch"` |
| `nemotron_onnx_cpu_intra_threads` | medium+ | number of ONNX CPU threads for the Nemotron graph (default 4) |
| `nemotron_onnx_dir` | medium+ | a local copy of the Nemotron model folder of `maai-kyoto/nemotron-streaming-onnx` |
| `cache_dir`, `force_download` | all | same as for the other models |

- With `device="cuda"`, everything runs on the GPU in FP32, as with the Mimi encoder models (the Mimi and Nemotron graphs use the CUDA execution provider). The 8-bit Nemotron is CPU only.
- On the GPU, ONNX Runtime's default CUDA settings apply (TF32 matrix multiplication on recent GPUs), so the outputs differ slightly (about 1e-3) from those on the CPU. This is also the same as with the Mimi encoder models.

<br>

## Files

The v3 model files (`vap_v3_<size>[_mc]_<lang>.pt` in `maai-kyoto/vap_<lang>`) do not include the encoders.
The encoders are downloaded from their sources on first use.

| Encoder | Source | License |
| --- | --- | --- |
| CPC | [CPC_audio](https://github.com/facebookresearch/CPC_audio) (LibriLight 60k) | see the original repository |
| Mimi | [maai-kyoto/continuous-mimi-onnx](https://huggingface.co/maai-kyoto/continuous-mimi-onnx) (converted from [kyutai/mimi](https://huggingface.co/kyutai/mimi)); `kyutai/mimi` is used for batch inference | CC BY 4.0 |
| Nemotron | [maai-kyoto/nemotron-streaming-onnx](https://huggingface.co/maai-kyoto/nemotron-streaming-onnx) (converted from [nvidia/nemotron-3.5-asr-streaming-0.6b](https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b) for Japanese and [nvidia/nemotron-speech-streaming-en-0.6b](https://huggingface.co/nvidia/nemotron-speech-streaming-en-0.6b) for English); the original weights are used for batch inference | OpenMDW-1.1 / NVIDIA Open Model License |
| large | [mistralai/Voxtral-Mini-4B-Realtime-2602](https://huggingface.co/mistralai/Voxtral-Mini-4B-Realtime-2602) (about 9 GB) | Apache 2.0 |

`size="large"` needs `transformers` with `VoxtralRealtimeForConditionalGeneration` (tested with 5.5.3).

<br>

## Sample Scripts

- [With 2 wav file inputs](../example/v3/vap_v3_2wav.py) 🎵
- [With 2 wav file inputs, batch inference](../example/v3/batch_v3_2wav.py) 🎵
