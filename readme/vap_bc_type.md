<h1>
<p align="center">
Backchannel Prediction Model (Timing + Interpretable Latent Type)
</p>
</h1>
<p align="center">
README: <a href="vap_bc_type.md">English</a> | <a href="vap_bc_type_JP.md">Japanese (日本語)</a>
</p>

Set the `mode` parameter of `Maai` (or `MaaiBatch` / `MaaiMultiple`) to `"bc_type"` with `model_type="normal-ver2"` and `frame_rate=12.5`.

This model takes 2-channel 16 kHz audio (`audio_ch1` = user, `audio_ch2` = system) and uses the **pretrained (non-finetuned) Mimi 12.5 Hz encoder** to jointly predict:
1. **Backchannel timing** 0.5 s ahead (`p_bc`) and current-frame detection (`p_bc_detect`),
2. **Conditional latent backchannel type distribution** (`p_bc_type`, `bc_type_id`) over **8 interpretable clusters** combining surface form and speaker-normalized prosody (pitch height/contour, duration, loudness, repetition),
3. **Continuous 48-d L2-normalized latent backchannel embedding** (`bc_emb`) aligned with `BackchannelEncoder`.

Every checkpoint bundles rich **semantic interpretation metadata** (`maai.interpret_bc_type(result)`) and the **latent audio encoder parameters** (`BackchannelEncoder`, `BackchannelLibrary`), allowing spoken dialogue systems or robots to both understand predicted backchannel semantics and retrieve the closest backchannel audio clip from their own TTS/recorded library in real time.

## Interpretable Latent Backchannel Clusters (Japanese, K=8)

| Code | Short Name | Pragmatic Role | Prosody & Representative Surface Forms |
| --- | --- | --- | --- |
| **C1** | short-quiet (un) | subtle continuer / quiet listening | dur=0.26s, -5.0 dB, lower F0 (`うん`, `うんうん`) |
| **C2** | falling-expressive (un/hai) | clear acknowledgement / understanding | dur=0.44s, strong falling pitch↘ (`うん`, `はい`) |
| **C3** | long-rising (aa/hee) | interest / surprise / emotional assessment | dur=0.80s, +1.3 st rising↗, loud (`ああ`, `あー`, `へえ`) |
| **C4** | short-crisp (hai/a) | crisp acknowledgement / polite confirmation | dur=0.24s, +1.1 dB (`はい`, `あ`, `あっ`) |
| **C5** | neutral-firm (un/uun) | firm agreement / steady continuer | dur=0.45s, flat pitch, +2.6 dB (`うん`, `うーん`) |
| **C6** | repeated (un-un) | emphatic agreement / rhythmic repetition | dur=0.79s, ~2.7 peaks (`うんうん`, `うんうんうん`) |
| **C7** | long-deep (un/uun) | reflective listening / thoughtful uptake | dur=0.73s, -1.3 st, softer (`うん`, `うーん`) |
| **C8** | ultra-short (a/un/n) | instant noticing / micro-acknowledgement | dur=0.10s single pulse (`あ`, `うん`, `あっ`, `ん`) |

## Usage

### 1. Real-Time Prediction + Semantic Interpretation (`Maai`)

```python
from maai import Maai, MaaiInput, MaaiOutput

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
    device="cpu",
    model_type="normal-ver2",
)
maai.start()

while True:
    result = maai.get_result()
    output.update(result)
    info = maai.interpret_bc_type(result, top_k=3, timing_threshold=0.5)
    if info["should_backchannel"]:
        print(info["predicted_code"], info["short_name_en"], info["pragmatic_role_en"])
```

### 2. Offline Batch Inference (`MaaiBatch`)

```python
from maai import MaaiBatch

batch = MaaiBatch(mode="bc_type", lang="jp", frame_rate=12.5, device="cpu")
out = batch.process(wav_user, wav_sys)
# out["p_bc"] (T,), out["p_bc_type"] (T, 8), out["bc_type_id"] (T,), out["bc_emb"] (T, 48)
frames = MaaiBatch.to_frames(out)
info = batch.interpret_bc_type(frames[100])
```

### 3. Encoding Backchannel Audio & Matching a Voice Library (`BackchannelEncoder` / `BackchannelLibrary`)

For exact Praat-based prosody parity with training, optionally install `praat-parselmouth` (`pip install "maai[bc-type]"`). Without it, `BackchannelEncoder` automatically uses a built-in pure `numpy`/`scipy` fallback.

```python
from maai import BackchannelEncoder, BackchannelLibrary

encoder = BackchannelEncoder(lang="jp", device="cpu")
enc = encoder.encode_file("my_backchannel_aa.wav")
print(enc["embedding"].shape)               # (48,)
print(enc["cluster_info"]["label_en"])      # C3: long, rising↗ [ああ/あー]

# Index your system's backchannel audio library once and retrieve in real time
lib = BackchannelLibrary(encoder=encoder)
lib.add_directory("path/to/tts_backchannels")
lib.save("bc_library.pt")

# At runtime, match directly against Maai(mode="bc_type").get_result()
matches = lib.match(result, top_k=3)
best_wav_path = matches[0]["path"]
```

## Parameters

| `lang` | `model_type` | `frame_rate` | `context_len_sec` | HuggingFace Repo |
| --- | --- | --- | --- | --- |
| `jp` | `normal-ver2` (pretrained Mimi) | `12.5` | `20` | `maai-kyoto/vap_bc_type_jp` |
