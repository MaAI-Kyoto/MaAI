<h1>
<p align="center">
ターンテイキング (VAP) モデル v3
</p>
</h1>
<p align="center">
README: <a href="vap_v3.md">English </a> | <a href="vap_v3_JP.md">Japanese (日本語) </a>
</p>

このモデルは、[VAP モデル](vap_JP.md) と同じく**話者の近い未来の音声活動**を予測します。
凍結した音声エンコーダの全層を重み付きで統合し、30 秒のコンテキストで予測します。速度と精度に応じて4種類のサイズがあります。

- `Maai` クラスの `mode` に `"vap"`、`model_type` に `"ver3"` を指定し、`size` でサイズを選択してください（[モデルの選択](#モデルの選択)を参照）。
- 入力は 16kHz の2チャネル（2話者）の音声です。
- `mc=True`（デフォルト）の場合はノイズロバストモデルを使用します。ノイズロバストモデルがない場合は通常のモデルを使用します。
- v3 モデルは 12.5 Hz・30 秒コンテキストで動作します。`frame_rate` と `context_len_sec` は自動で設定されます。

<br>

## クイックスタート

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

`size="large"` には GPU（`device="cuda"`）が必要です。

### バッチ推論（録音済み音声）

[`MaaiBatch`](batch_JP.md) を使うと、録音全体をまとめて処理できます（CPU・GPU のどちらでも動作します）。出力は上のストリーミング推論と同じ値になります。

```python
from maai import MaaiBatch

batch = MaaiBatch(mode="vap", lang="jp", model_type="ver3", size="medium+", device="cuda")
result = batch.process(wav_ch1, wav_ch2)    # 16kHz の float32 配列
result["p_now"]      # (n_frames, 2)
result["time_sec"]   # 各予測の時刻（秒）
```

### 複数モデルの同時実行

[`MaaiMultiple`](multiple_JP.md) と [`MaaiBatch`](batch_JP.md) の `configs` に `"model_type": "ver3"` と `"size"` を指定すると、v3 モデルを他のモデルと同時に実行できます。
v3 モデルは独自のエンコーダを使用し、12.5 Hz で動作するため、Mimi エンコーダのモデル（`model_type="normal-ver2"`）と組み合わせられます。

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

## モデルの選択

`size` で4種類のモデルから選択します。

| `size` | エンコーダ | 動作環境 | 80 ミリ秒フレームあたりの処理時間（目安） |
| --- | --- | --- | --- |
| `"small"` | CPC | CPU | 約 7 ミリ秒 |
| `"medium"` | Mimi | CPU | 約 22 ミリ秒 |
| `"medium+"` | Mimi + Nemotron | CPU | 約 60 ミリ秒（Nemotron は 8 bit） |
| `"large"` | ストリーミング音声 LLM（Voxtral Mini 4B Realtime） | GPU | 約 57 ミリ秒 |

- CPU の処理時間は、8 コアの CPU で `Maai.process` を1回呼び出したときの値です。計算環境によって異なります。
- `"large"` にはノイズロバストモデルはありません。`mc=True` でも通常のモデルを使用します。

<br>

## 対応言語

<table>
<thead>
<tr>
<th rowspan="2" align="left">言語</th>
<th rowspan="2" align="left"><code>lang</code></th>
<th colspan="2"><code>"small"</code></th>
<th colspan="2"><code>"medium"</code></th>
<th colspan="2"><code>"medium+"</code></th>
<th><code>"large"</code></th>
</tr>
<tr>
<th>通常</th>
<th>ノイズロバスト</th>
<th>通常</th>
<th>ノイズロバスト</th>
<th>通常</th>
<th>ノイズロバスト</th>
<th>通常</th>
</tr>
</thead>
<tbody>
<tr>
<td rowspan="2"><b>日本語</b></td>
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
<td><b>英語</b></td>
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

✅ 利用可能 ／ <sub>MIT</sub> MIT ライセンスで公開

<br>

## 精度

比較したどのモデルの学習にも使用していないテスト用の会話で、ターンテイキング予測の性能を評価しました。
日本語は 273 会話（オンライン会話と対面対話）、英語は 274 会話（Switchboard と英語のオンライン会話）です。
評価指標は、VAP の評価と同じく、3種類のイベントに対する AUC です。

- **交代・継続**: 両話者が沈黙したときに、相手が話し始める（交代）か、同じ話者が話し続ける（継続）か。
- **重なり**: 話している人に相手が重ねて話し始めたとき（0.5 秒以上の重なり）、相手がそのまま発話権を取る（交代）か、
  引き下がる（相槌）か。重なりの最初の 0.5 秒で評価します。
- **交代の予測**: 沈黙の直前の発話区間で、その後に交代が起きるかどうか。

「平均」は3つの AUC の平均です。「雑音あり」は、同じテストデータの各チャネルに雑音（SNR 0〜20 dB）を加え、
さらに確率 0.5 で残響を加えた条件です。ノイズロバストモデル（mc）はこの条件を想定しています。各列の最良値を太字で示しています。

### 日本語（`lang="jp"`）

| モデル | 平均 | 交代・継続 | 重なり | 交代の予測 | 雑音あり 平均 |
| --- | --- | --- | --- | --- | --- |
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

### 日本語（`lang="jp_kyoto"`、MIT）

| モデル | 平均 | 交代・継続 | 重なり | 交代の予測 | 雑音あり 平均 |
| --- | --- | --- | --- | --- | --- |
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

### 英語（`lang="en"`）

| モデル | 平均 | 交代・継続 | 重なり | 交代の予測 | 雑音あり 平均 |
| --- | --- | --- | --- | --- | --- |
| 現行 `normal-ver2`（Mimi） | 0.836 | 0.951 | 0.696 | 0.861 | 0.717 |
| 現行 `normal-ver2`（Mimi）mc | 0.831 | 0.947 | 0.694 | 0.851 | 0.778 |
| v3 small | 0.851 | 0.959 | 0.710 | 0.884 | 0.732 |
| v3 small mc | 0.852 | 0.960 | 0.709 | 0.888 | 0.822 |
| v3 medium | 0.868 | 0.966 | 0.724 | 0.913 | 0.779 |
| v3 medium mc | 0.870 | 0.967 | 0.728 | 0.916 | 0.846 |
| v3 medium+ | 0.878 | 0.972 | 0.731 | 0.931 | 0.816 |
| v3 medium+ mc | 0.878 | 0.972 | 0.732 | 0.931 | **0.865** |
| v3 large | **0.888** | **0.976** | **0.737** | **0.951** | 0.855 |

- 「現行」は、同じ `lang` で公開している既存のモデルです。
- v3 の値はバッチ推論で求めたものです。`Maai` のストリーミング推論でも、丸め誤差の範囲で同じ値になります。
- CPU でデフォルトの 8 bit の Nemotron を使用した場合も、medium+（日本語）の平均は FP32 と同じ 0.906 です（差は 0.00004）。

<br>

## 出力

キーは [VAP モデル](vap_JP.md#出力) の2チャネルモデルと同じです。ただし、v3 モデルは予測する区間（ビン）が異なります。

| キー | 説明 |
| --- | --- |
| `p_now` | `[float, float]`: 次の 0〜720 ミリ秒で各話者が発話権を持つ確率 |
| `p_future` | `[float, float]`: 720〜2400 ミリ秒先について同様 |
| `vad` | `[float, float]`: 現フレームにおける各チャネルの音声活動の確率 |

- `return_p_bins=True` を指定すると、`p_bins`（4つのビン（0〜240, 240〜720, 720〜1440, 1440〜2400 ミリ秒）ごとの音声活動確率）と、`p_bins_now` / `p_bins_future`（それぞれ `p_now` / `p_future` の範囲での平均）も返されます。
- 最初の結果は、最初の 80 ミリ秒のフレームの後に出力されます。
- Mimi や Nemotron を使用するモデルは内部で入力を 5 ミリ秒遅らせているため、各予測がそのフレームの終わりより後の音声を使用することはありません。

<br>

## パラメータ一覧

| パラメータ | 対象 | 説明 |
| --- | --- | --- |
| `mimi_onnx_cpu_intra_threads`、`mimi_onnx_cpu_inter_threads`、`mimi_onnx_allow_spinning` | medium、medium+ | Mimi エンコーダのモデルと同じです（v3 の Mimi は全層を出力する FP32 のグラフです） |
| `mimi_onnx_fp32_path`、`mimi_onnx_fp32_meta_path` | medium、medium+ | ローカルに保存した `continuous_mimi_alllayers_b2_fp32.onnx` / `.json` のパス |
| `nemotron_onnx_precision` | medium+ | `mimi_onnx_precision` と同様です。`"nb8"`（重みとの積を 8 bit で計算し、約2倍高速。CPU 専用で、CPU でのデフォルト）、`"fp32"`（CUDA でのデフォルト）、`"torch"` |
| `nemotron_onnx_cpu_intra_threads` | medium+ | Nemotron の ONNX グラフの CPU スレッド数（デフォルト 4） |
| `nemotron_onnx_dir` | medium+ | ローカルに保存した `maai-kyoto/nemotron-streaming-onnx` の Nemotron のモデルのフォルダ |
| `cache_dir`、`force_download` | すべて | 他のモデルと同じです |

- `device="cuda"` の場合は、Mimi エンコーダのモデルと同じく、すべて GPU 上の FP32 で動作します（Mimi と Nemotron のグラフは CUDA 実行プロバイダーで実行します）。8 bit の Nemotron は CPU 専用です。
- GPU では ONNX Runtime の CUDA の既定の設定（新しい GPU では TF32 の行列積）を使用するため、出力は CPU の場合とわずかに（1e-3 程度）異なります。これも Mimi エンコーダのモデルと同じです。

<br>

## ファイル

v3 のモデルファイル（`maai-kyoto/vap_<lang>` の `vap_v3_<size>[_mc]_<lang>.pt`）にはエンコーダは含まれていません。
エンコーダは初回実行時にそれぞれの配布元からダウンロードされます。

| エンコーダ | 配布元 | ライセンス |
| --- | --- | --- |
| CPC | [CPC_audio](https://github.com/facebookresearch/CPC_audio)（LibriLight 60k） | 元のリポジトリを参照 |
| Mimi | [maai-kyoto/continuous-mimi-onnx](https://huggingface.co/maai-kyoto/continuous-mimi-onnx)（[kyutai/mimi](https://huggingface.co/kyutai/mimi) から変換）。バッチ推論では `kyutai/mimi` を使用 | CC BY 4.0 |
| Nemotron | [maai-kyoto/nemotron-streaming-onnx](https://huggingface.co/maai-kyoto/nemotron-streaming-onnx)（日本語は [nvidia/nemotron-3.5-asr-streaming-0.6b](https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b)、英語は [nvidia/nemotron-speech-streaming-en-0.6b](https://huggingface.co/nvidia/nemotron-speech-streaming-en-0.6b) から変換）。バッチ推論では元の重みを使用 | OpenMDW-1.1 / NVIDIA Open Model License |
| large | [mistralai/Voxtral-Mini-4B-Realtime-2602](https://huggingface.co/mistralai/Voxtral-Mini-4B-Realtime-2602)（約 9 GB） | Apache 2.0 |

`size="large"` には、`VoxtralRealtimeForConditionalGeneration` を含む `transformers` が必要です（5.5.3 で動作を確認しています）。

<br>

## サンプルスクリプト

- [wav ファイル2本の入力](../example/v3/vap_v3_2wav.py) 🎵
- [wav ファイル2本のバッチ推論](../example/v3/batch_v3_2wav.py) 🎵
