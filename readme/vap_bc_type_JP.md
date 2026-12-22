<h1>
<p align="center">
相槌予測モデル（タイミング ＋ 解釈可能な潜在種類）
</p>
</h1>
<p align="center">
README: <a href="vap_bc_type.md">English</a> | <a href="vap_bc_type_JP.md">Japanese (日本語)</a>
</p>

`Maai`（または `MaaiBatch` / `MaaiMultiple`）の `mode` に `"bc_type"`、`model_type="normal-ver2"`、`frame_rate=12.5` を指定して利用します。

本モデルは2チャネル16 kHz音声（`audio_ch1` = ユーザ音声、`audio_ch2` = システム音声）を入力とし、**ファインチューニングなしの事前学習済み Mimi（12.5 Hz）** をエンコーダとして以下をリアルタイム・因果的に予測します：
1. **相槌タイミング予測**（0.5秒先 `p_bc`）および現在フレーム相槌検出（`p_bc_detect`）
2. **相槌の潜在種類分布**（`p_bc_type`, `bc_type_id`）：表層表現と話者正規化韻律（ピッチ高さ・抑揚・傾き・長さ・強弱・反復）を統合した **解釈可能な8クラスタ** 上の条件付き確率分布
3. **48次元連続潜在相槌ベクトル**（`bc_emb`）：`BackchannelEncoder` と同一空間上の L2 正規化ベクトル

モデルファイルには **C1〜C8 の意味解釈メタデータ**（`maai.interpret_bc_type(result)`）と **相槌音声エンコーダ用パラメータ**（`BackchannelEncoder` / `BackchannelLibrary`）が同梱されており、対話システム・ロボット側で予測された相槌の意味を参照したり、手元の相槌音声ライブラリ（TTS・録音）から最適な音声をリアルタイム検索したりできます。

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
        print(info["predicted_code"], info["short_name_ja"], info["pragmatic_role_ja"])
```

### 2. 録音済み音声のオフラインバッチ推論（`MaaiBatch`）

```python
from maai import MaaiBatch

batch = MaaiBatch(mode="bc_type", lang="jp", frame_rate=12.5, device="cpu")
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

| `lang` | `model_type` | `frame_rate` | `context_len_sec` | HuggingFace リポジトリ |
| --- | --- | --- | --- | --- |
| `jp` | `normal-ver2`（FTなし Mimi） | `12.5` | `20` | `maai-kyoto/vap_bc_type_jp` |
