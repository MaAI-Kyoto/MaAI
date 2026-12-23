<h1>
<p align="center">
ターンテイキング（VAP）モデル v3
</p>
</h1>
<p align="center">
README: <a href="vap_v3.md">English </a> | <a href="vap_v3_JP.md">Japanese (日本語) </a>
</p>

v3 モデルは、**2 人の話者の少し先の発話の有無**を予測します（出力は [VAP モデル](vap_JP.md) と同じです）。
速さと精度の違う 4 つの大きさがあります。固定した音声エンコーダーの全層を重み付きで合わせ、会話の直近 30 秒を見ます。

| `size` | エンコーダー | 動かす場所 | 80 ms 1 フレームの計算時間（目安） |
|---|---|---|---|
| `"small"` | CPC | CPU | 約 7 ms |
| `"medium"` | Mimi | CPU | 約 22 ms |
| `"medium+"` | Mimi + Nemotron | CPU | 約 60 ms（Nemotron は 8 bit） |
| `"large"` | ストリーミングの音声 LLM（Voxtral Mini 4B Realtime） | GPU | 約 57 ms |

CPU の時間は、CPU 8 コアで `Maai.process` を 1 回呼んだときのものです。マシンによって変わります。

- `Maai` クラスで `mode="vap"`、`model_type="normal-ver3"`、`size` を指定します。
- 入力は 16kHz の 2 チャネル音声（2 人の話者）です。
- `lang` は `"jp"`、`"jp_kyoto"`、`"en"` です。`mc=True`（既定）では、雑音に強いモデルがあればそれを使います。
- v3 モデルは 12.5 Hz・文脈 30 秒で動きます。`frame_rate` と `context_len_sec` は使いません。

<br>

## クイックスタート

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

`size="large"` は GPU（`device="cuda"`）が必要です。

### 録音済み音声（バッチ推論）

`MaaiBatch` は録音全体を一度に計算します（CPU でも GPU でも）。値は上のストリーミングと同じです。

```python
from maai import MaaiBatch

batch = MaaiBatch(mode="vap", lang="jp", model_type="normal-ver3", size="medium+", device="cuda")
result = batch.process(wav_ch1, wav_ch2)    # 16 kHz の float32 配列
result["p_now"]      # (n_frames, 2)
result["time_sec"]   # 各予測の時刻
```

### ほかのモデルと一緒に

`MaaiMultiple` と `MaaiBatch` の `configs` に、`"model_type": "normal-ver3"` と `"size"` で並べられます。v3 モデルは自分の
エンコーダーを使い、12.5 Hz で動くので、Mimi のモデル（`model_type="normal-ver2"`）と組み合わせられます。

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

## 精度

比べたどのモデルの学習にも使っていない test の会話で、ターンテイキングの予測を評価しました。日本語は 273 会話（オンラインと
対面の対話）、英語は 274 会話（Switchboard と英語のオンラインの対話）です。点は、VAP の評価と同じ 3 種類のイベントの AUC です。

- **交代・継続**: 2 人とも黙ったとき、相手が話し始めるか、同じ人が話し続けるか。
- **重なり**: 話している人に相手がかぶせて話し始めたとき（0.5 秒以上の重なり）、相手がそのまま発話権を取るか（交代）、
  引くか（相槌）。重なりの最初の 0.5 秒で評価します。
- **交代の予測**: 沈黙の直前の発話の中で、この後に交代が起きるか。

「平均」は 3 つの平均です。「雑音あり」は、同じ test の各チャネルに雑音（SNR 0〜20 dB）と、確率 0.5 で残響を加えたもので、
雑音に強い `mc` のモデルはこの条件向けです。各列で一番よい値を太字にしています。

**日本語（`lang="jp"`）**。比べる相手は今の `jp` のモデルです。

| モデル | 平均 | 交代・継続 | 重なり | 交代の予測 | 雑音あり 平均 |
|---|---|---|---|---|---|
| 現行 `normal-ver2`（Mimi） | 0.879 | 0.956 | 0.755 | 0.926 | 0.779 |
| 現行 `normal-ver2`（Mimi）mc | 0.879 | 0.955 | 0.754 | 0.927 | 0.850 |
| 現行 `normal`（CPC、10 Hz） | 0.860 | 0.947 | 0.720 | 0.914 | 0.715 |
| 現行 `normal`（CPC、10 Hz）mc | 0.861 | 0.948 | 0.722 | 0.913 | 0.816 |
| v3 small | 0.892 | 0.965 | 0.775 | 0.936 | 0.747 |
| v3 small mc | 0.894 | 0.966 | 0.778 | 0.937 | 0.870 |
| v3 medium | 0.901 | 0.972 | 0.785 | 0.946 | 0.835 |
| v3 medium mc | 0.900 | 0.969 | 0.786 | 0.945 | 0.884 |
| v3 medium+ | 0.906 | 0.975 | 0.792 | 0.952 | 0.861 |
| v3 medium+ mc | 0.906 | 0.974 | 0.793 | 0.952 | **0.894** |
| v3 large | **0.913** | **0.978** | **0.799** | **0.960** | 0.892 |

**日本語・京都のデータのみ（`lang="jp_kyoto"`、MIT）**。比べる相手は今の `jp_kyoto` のモデルです。

| モデル | 平均 | 交代・継続 | 重なり | 交代の予測 | 雑音あり 平均 |
|---|---|---|---|---|---|
| 現行 `normal-ver2`（Mimi） | 0.868 | 0.944 | 0.758 | 0.902 | 0.763 |
| 現行 `normal-ver2`（Mimi）mc | 0.872 | 0.952 | 0.754 | 0.908 | 0.843 |
| 現行 `normal`（CPC、10 Hz） | 0.840 | 0.929 | 0.710 | 0.880 | 0.668 |
| 現行 `normal`（CPC、10 Hz）mc | 0.844 | 0.936 | 0.710 | 0.887 | 0.798 |
| v3 small | 0.872 | 0.940 | 0.771 | 0.905 | 0.711 |
| v3 small mc | 0.876 | 0.944 | 0.771 | 0.911 | 0.852 |
| v3 medium | 0.888 | 0.957 | 0.781 | 0.926 | 0.823 |
| v3 medium mc | 0.885 | 0.953 | 0.780 | 0.923 | 0.868 |
| v3 medium+ | 0.894 | 0.962 | 0.787 | 0.932 | 0.858 |
| v3 medium+ mc | 0.894 | 0.963 | 0.787 | 0.934 | 0.880 |
| v3 large | **0.907** | **0.971** | **0.794** | **0.954** | **0.885** |

**英語（`lang="en"`）**。比べる相手は今の `en` の Mimi のモデルです（v3 の small は学習中です）。

| モデル | 平均 | 交代・継続 | 重なり | 交代の予測 | 雑音あり 平均 |
|---|---|---|---|---|---|
| 現行 `normal-ver2`（Mimi） | 0.836 | 0.951 | 0.696 | 0.861 | 0.717 |
| 現行 `normal-ver2`（Mimi）mc | 0.831 | 0.947 | 0.694 | 0.851 | 0.778 |
| v3 medium | 0.868 | 0.966 | 0.724 | 0.913 | 0.779 |
| v3 medium+ | 0.878 | 0.972 | 0.731 | 0.931 | 0.816 |
| v3 medium+ mc | 0.878 | 0.972 | 0.732 | 0.931 | **0.865** |
| v3 large | **0.888** | **0.976** | **0.737** | **0.951** | 0.855 |

v3 の点は録音全体を一度に計算したもので、`Maai` のストリーミングでも丸め誤差の範囲で同じ値になります。CPU で既定の 8 bit の
Nemotron を使う場合も、medium+（日本語）の点は FP32 と同じ 0.906 です（差は 0.00004）。

<br>

## 出力

[VAP モデル](vap_JP.md) と同じです: `p_now`、`p_future`、`vad`、`return_p_bins=True` なら `p_bins`、`p_bins_now`、
`p_bins_future`。最初の結果は最初の 80 ms のフレームの後に出ます。Mimi や Nemotron を使うモデルは中で入力を 5 ms
遅らせるので、予測がそのフレームの終わりより後の音声を使うことはありません。

<br>

## 設定

| 引数 | 対象 | 意味 |
|---|---|---|
| `mimi_onnx_cpu_intra_threads`、`mimi_onnx_cpu_inter_threads`、`mimi_onnx_allow_spinning` | medium、medium+ | Mimi のモデルと同じ（v3 の Mimi は全層を返す FP32 のグラフ） |
| `mimi_onnx_fp32_path`、`mimi_onnx_fp32_meta_path` | medium、medium+ | `continuous_mimi_alllayers_b2_fp32.onnx` / `.json` の手元の写し |
| `nemotron_onnx_precision` | medium+ | `mimi_onnx_precision` と同じ扱い: `"nb8"`（重みとの積を 8 bit に、約 2 倍速い。CPU のみで、CPU での既定）、`"fp32"`（CUDA での既定）、`"torch"` |
| `nemotron_onnx_cpu_intra_threads` | medium+ | Nemotron のグラフの ONNX の CPU スレッド数（既定 4） |
| `nemotron_onnx_dir` | medium+ | `maai-kyoto/nemotron-streaming-onnx` の Nemotron のモデルのフォルダの手元の写し |
| `cache_dir`、`force_download` | すべて | ほかのモデルと同じ |

`device="cuda"` では、Mimi のモデルと同じく、すべて GPU 上の FP32 で動きます（Mimi と Nemotron のグラフは CUDA の実行プロバイダー）。8 bit の Nemotron は CPU 用です。Mimi のモデルと同じく ONNX Runtime の CUDA の既定の設定（新しい GPU では TF32 の行列積）で動くので、値は CPU と少し（1e-3 程度）違います。

<br>

## ファイル

v3 のファイル（`maai-kyoto/vap_<lang>` の `vap_v3_<size>[_mc]_<lang>.pt`）にはエンコーダーは入っていません。
エンコーダーは初回にそれぞれの配布元から取得します。

| エンコーダー | 配布元 | ライセンス |
|---|---|---|
| CPC | [CPC_audio](https://github.com/facebookresearch/CPC_audio)（LibriLight 60k） | 元のリポジトリを参照 |
| Mimi | [maai-kyoto/continuous-mimi-onnx](https://huggingface.co/maai-kyoto/continuous-mimi-onnx)（[kyutai/mimi](https://huggingface.co/kyutai/mimi) から作成）。バッチ推論では `kyutai/mimi` | CC BY 4.0 |
| Nemotron | [maai-kyoto/nemotron-streaming-onnx](https://huggingface.co/maai-kyoto/nemotron-streaming-onnx)（日本語は [nvidia/nemotron-3.5-asr-streaming-0.6b](https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b)、英語は [nvidia/nemotron-speech-streaming-en-0.6b](https://huggingface.co/nvidia/nemotron-speech-streaming-en-0.6b) から作成）。バッチ推論では元の重み | OpenMDW-1.1 / NVIDIA Open Model License |
| large | [mistralai/Voxtral-Mini-4B-Realtime-2602](https://huggingface.co/mistralai/Voxtral-Mini-4B-Realtime-2602)（約 9 GB） | Apache 2.0 |

`size="large"` には、`VoxtralRealtimeForConditionalGeneration` のある `transformers` が必要です（5.5.3 で動きます）。
