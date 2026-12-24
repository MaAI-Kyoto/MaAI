<h1>
<p align="center">
相槌予測モデル（タイミング ＋ 解釈可能な潜在種類）
</p>
</h1>
<p align="center">
README: <a href="vap_bc_type.md">English</a> | <a href="vap_bc_type_JP.md">Japanese (日本語)</a>
</p>

`Maai`（または `MaaiBatch` / `MaaiMultiple`）の `mode` に `"bc_type"` を指定して利用します。**v3 モデル**（`model_type="ver3"`、`size="small" | "medium" | "medium+"`、**推奨**）と **v2 モデル**（`model_type="normal-ver2"`、`frame_rate=12.5`）の両方に対応しています。

本モデルは2チャネル16 kHz音声（`audio_ch1` = ユーザ音声、`audio_ch2` = システム音声）を入力とし、12.5 Hz で以下をリアルタイム・因果的に予測します：
1. **相槌タイミング予測**（0.5秒先 `p_bc`）および現在フレーム相槌検出（`p_bc_detect`）
2. **相槌の潜在種類分布**（`p_bc_type`, `bc_type_id`）：表層表現と話者正規化韻律（ピッチ高さ・抑揚・傾き・長さ・強弱・反復）を統合した **解釈可能な8クラスタ** 上の条件付き確率分布
3. **48次元連続潜在相槌ベクトル**（`bc_emb`）：`BackchannelEncoder` と同一空間上の L2 正規化ベクトル

モデルファイルには **C1〜C8 の意味解釈メタデータ**（`maai.interpret_bc_type(result)`）と **相槌音声エンコーダ用パラメータ**（`BackchannelEncoder` / `BackchannelLibrary`）が同梱されており、対話システム・ロボット側で予測された相槌の意味を参照したり、手元の相槌音声ライブラリ（TTS・録音）から最適な音声をリアルタイム検索したりできます。

## モデルバリエーション（日本語・`lang="jp"`）

v3 モデルは凍結エンコーダ全層の重み付き統合と 30 秒コンテキストの CrossNorm ステレオ Trunk を用います（[VAP モデル v3](vap_v3_JP.md) と同一エンコーダ構成。`frame_rate`・`context_len_sec` は自動設定されます）。日本語評価セット（4,714 相槌イベント）での比較：

| `model_type` | `size` | エンコーダ | 動作環境 / 80ms フレーム目安 | Timing F1 ↑ | Pre-onset Acc / MF1 ↑ | Pre-onset PPL ↓ | Emb Cos ↑ |
| --- | --- | --- | --- | ---: | --- | ---: | ---: |
| `"ver3"` | `"medium+"` *（推奨）* | Mimi（全9層）+ Nemotron ASR | CPU（約 60 ms）/ GPU | **0.5330** | **33.05% / 0.3166** | **5.891** | **0.4360** |
| `"ver3"` | `"medium"` | Mimi（全9層） | CPU（約 22 ms）/ GPU | 0.5242 | 31.63% / 0.3051 | 6.018 | 0.4209 |
| `"ver3"` | `"small"` | CPC | CPU（約 7 ms）/ GPU | 0.5176 | 32.14% / 0.3070 | 6.047 | 0.4202 |
| `"normal-ver2"` | — | Mimi（最終層、FTなし） | CPU（約 20 ms）/ GPU | 0.4577 | 30.59% / 0.2920 | 6.244 | 0.3598 |

## 解釈可能な潜在相槌クラスタ（日本語・K=8）

| コード | 短縮名 | 語用論的役割 | 韻律特徴・代表表層語 |
| --- | --- | --- | --- |
| **C1** | 短め・静か (うん) | 控えめな継続促し・軽い傾聴 | 0.26s, -5.0 dB, 低めピッチ（`うん`, `うんうん`） |
| **C2** | 下降調・抑揚大 (うん/はい) | 明確な了解・納得・確認 | 0.44s, 強い下降調↘・抑揚大（`うん`, `はい`） |
| **C3** | 長め・上昇調 (ああ/へえ) | 感心・驚き・新情報への感情反応 | 0.80s, +1.3 st 上昇調↗・強め（`ああ`, `あー`, `へえ`） |
| **C4** | 短め・明瞭 (はい/あ) | てきぱきとした応答・丁寧な承認 | 0.24s, +1.1 dB（`はい`, `あ`, `あっ`） |
| **C5** | 標準・強め平坦 (うん/うーん) | しっかりした同意・肯定 | 0.45s, 平坦ピッチ, +2.6 dB（`うん`, `うーん`） |
| **C6** | 反復 (うんうん) | 積極的共感・テンポよい同意の連打 | 0.79s, 約2.7ピーク（`うんうん`, `うんうんうん`） |
| **C7** | 長め・低め (うん/うーん) | じっくりとした傾聴・熟考・深い納得 | 0.73s, -1.3 st, 控えめ（`うん`, `うーん`） |
| **C8** | 超短尺 (あ/うん/ん) | 瞬間的な気づき・極小の合図 | 0.10s 単発（`あ`, `うん`, `あっ`, `ん`） |

## 使い方

### 1. リアルタイム予測 ＋ 意味解釈（`Maai`）

```python
from maai import Maai, MaaiInput, MaaiOutput

mic = MaaiInput.Mic()
zero = MaaiInput.Zero()
output = MaaiOutput.ConsoleBar()

maai = Maai(
    mode="bc_type",
    lang="jp",
    model_type="ver3",
    size="medium+",  # "small" (CPC), "medium" (Mimi全9層), "medium+" (Mimi全9層+Nemotron)
    audio_ch1=mic,
    audio_ch2=zero,
    device="cpu",
)
maai.start()

while True:
    result = maai.get_result()
    output.update(result)
    info = maai.interpret_bc_type(result, top_k=3, timing_threshold=0.5)
    if info["should_backchannel"]:
        print(info["predicted_code"], info["short_name_ja"], info["pragmatic_role_ja"])
```

### 2. 録音済み音声のオフラインバッチ推論（`MaaiBatch`）

```python
from maai import MaaiBatch

batch = MaaiBatch(mode="bc_type", lang="jp", model_type="ver3", size="medium+", device="cpu")
out = batch.process(wav_user, wav_sys)
# out["p_bc"] (T,), out["p_bc_type"] (T, 8), out["bc_type_id"] (T,), out["bc_emb"] (T, 48)
frames = MaaiBatch.to_frames(out)
info = batch.interpret_bc_type(frames[100])
```

### 3. 相槌音声からの潜在表現抽出 ＆ 音声ライブラリ検索（`BackchannelEncoder` / `BackchannelLibrary`）

学習時と完全一致する Praat 韻律抽出を使う場合は `pip install "maai[bc-type]"`（`praat-parselmouth`）を導入してください。未導入環境でも内蔵の `numpy`/`scipy` フォールバックで自動的に動作します。

```python
from maai import BackchannelEncoder, BackchannelLibrary

encoder = BackchannelEncoder(lang="jp", device="cpu")
enc = encoder.encode_file("my_backchannel_aa.wav")
print(enc["embedding"].shape)               # (48,)
print(enc["cluster_info"]["label_ja"])      # C3: 長め・上昇調↗ (ああ/あー)

# システム側の相槌音声集を一度だけインデックス化
lib = BackchannelLibrary(encoder=encoder)
lib.add_directory("path/to/tts_backchannels")
lib.save("bc_library.pt")

# 推論時は Maai(mode="bc_type").get_result() を渡すだけで最適な相槌音声を取得可能
matches = lib.match(result, top_k=3)
best_wav_path = matches[0]["path"]
```

## パラメータ一覧

| `lang` | `model_type` | `size` | `frame_rate` | `context_len_sec` | HuggingFace リポジトリ |
| --- | --- | --- | --- | --- | --- |
| `jp` | `ver3` | `small`, `medium`, `medium+` | `12.5`（固定） | `30`（固定） | `maai-kyoto/vap_bc_type_jp` |
| `jp` | `normal-ver2`（FTなし Mimi） | — | `12.5` | `20` | `maai-kyoto/vap_bc_type_jp` |
