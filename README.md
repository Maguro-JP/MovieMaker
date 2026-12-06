# MovieMaker

映像作成。AtelIer が「指示 → 工程を見せながら絵」なら、MovieMaker は
その先の「指示 → 工程を見せながら動画」。

## 仕組み

1. **入口は 2 つ**
   - 元絵がある: その絵を基準にし、キーフレームは元絵に寄せて作る。
     最後のキーフレームは元絵と完全一致する（動画はその絵に着地する）。
   - 元絵が無い: まず指示からサムネイル（基準の 1 枚）を作り、
     キーフレームはその場面を進めたものにする。
2. **キーフレーム**: 指示から場面の節目を決める（既定 3 枚）。
3. **補完（中割り）**: キーフレームの間を、動きを追って埋める。
   ブロックマッチングで動きベクトルを推定し（縮小画像から一段ずつ
   詰めるピラミッド方式）、中間の時刻の位置へ両側からワープして作る。
   単なるクロスディゾルブではない。動いている物は中間の位置に現れる。
4. **書き出し**: フレーム列を ffmpeg で mp4（h264 / yuv420p）にする。

## 使い方

```sh
# 元絵なし（サムネから）
python -m moviemaker "青い空の下、赤いボールが左から右へ転がる" -o movie.mp4

# 元絵あり（その絵に合わせる）
python -m moviemaker "絵に寄っていく" --source 元絵.png -o movie.mp4

# 実モデル（生成 AI）でキーフレームを作る（要 moviemaker-venv、後述）
~/workspace/moviemaker-venv/bin/python -m moviemaker "a red ball rolling on grass" --ai -o movie.mp4

# AtelIer のキーフレーム一式から（描く過程の動画）
python -m moviemaker --atelier 一式のフォルダ -o process.mp4

# 手動: 手持ちの画像をキーフレームに並べて作る
python -m moviemaker --frames 1枚目.png 2枚目.png 3枚目.png -o manual.mp4

# 編集: 並び・区間ごとの長さ・つなぎ方を JSON で指定して作る
python -m moviemaker --project project.json -o edited.mp4

# 画面（指示を入れると工程とキーフレームが見える）
python -m moviemaker.server   # http://127.0.0.1:8771/
```

Python 標準ライブラリのみ。動画の書き出しに ffmpeg が必要。
（`--ai` の実モデル生成だけは、別途 AI 用の環境が要る。下記参照。）

## 実モデル生成（--ai）

`--ai` を付けると、キーフレームの生成に実モデル（diffusers、
既定は Stable Diffusion v1.5）を使う `DiffusersProvider` に切り替わる。
サムネイルとキーフレーム 1 枚目をテキスト→画像で作り、2 枚目以降は
直前のキーフレームへの画像→画像（img2img）で場面を進める。
元絵（`--source`）がある場合は従来どおり元絵が基準になる。

前提（本体には混ぜない。AI 用の仮想環境で使う）:

- Python 仮想環境 `~/workspace/moviemaker-venv`
- torch 2.15.0（CPU 版）/ diffusers 0.43.0 / transformers 5.25.0
- 初回はモデルのダウンロードが走る。生成は CPU 前提。

```sh
~/workspace/moviemaker-venv/bin/python -m moviemaker \
  "a red ball rolling on grass" --ai \
  --ai-manifest manifest.json -o movie.mp4
```

- **指示の渡し方**: `--prompt` を指定しなければ、指示がそのまま
  プロンプトとしてモデルへ渡る。翻訳・整形・固定文の追加はしない。
  `--prompt "文"` を付けると、その文がプロンプトになり、指示は
  混ざらない（モデルに効く英語の文を自分で書きたいとき用）。
- `--negative`（ネガティブプロンプト）、`--seed`（既定 41）、
  `--steps`（既定 12）、`--model`（モデル ID）も指定できる。
- **生成記録（マニフェスト）**: `--ai-manifest パス` を付けると、
  実際にモデルへ渡した内容（stage / model / prompt /
  negative_prompt / seed / steps / guidance_scale / strength /
  生成サイズ）が JSON でそのパスへ書かれる。指示がモデルへ
  届いているかは、この記録で確かめられる。
- **画面からも作れる**: `python -m moviemaker.server` の画面に
  「生成 AI で作る」入口がある。指示・元絵・長さ・fps は上の欄と
  共用で、モデル・プロンプトの上書き・ネガティブ・seed・
  ステップ数・キーフレームの枚数を指定できる。生成には時間が
  かかるため、画面は状態（読み込み中／生成中／補完中）を表示し、
  出来たら通常の作成と同じ形で動画とキーフレーム（編集も可能）
  を出す。生成 AI の作成は同時に 1 本だけ。
- **失敗の理由**: ライブラリ未導入・モデル未取得・safetensors
  無し等で生成できないときは、CLI では「失敗: 理由」、画面では
  状態欄に理由が出る（`--ai` 専用の指定を `--ai` 無しで使うと、
  黙って無視せず使い方の誤りとして止まる）。
- 既定は反復確認向けに軽くしてある（steps=12、生成サイズは
  長辺 512・8 の倍数、アスペクト維持。返却時に要求サイズへ
  合わせる）。重くしたいときだけ `--steps` 等を上げる。
- サムネイルとキーフレーム 1 枚目は同じ生成を使い回し、
  パイプラインの読み込みも 1 回だけ（txt2img と img2img で
  部品を共有する）。
- **重みと通信の扱い**: 重みは safetensors 形式だけを読み込む
  （無いモデルはエラーで止まる。pickle 形式は使わない）。
  trust_remote_code は有効にしない。HuggingFace への接続は
  モデルの初回取得だけ（通常の HTTPS のみ、Xet 経路は使わない、
  テレメトリは止める）。取得済みのモデルではオフラインで読み込む
  ので、実行のたびの通信は発生しない。推論はすべてローカルで、
  指示文や生成した絵が外へ送られることはない。

## 長い動画（分割生成）

`make_animation` は通常、全フレームをメモリに作ってから書き出す。
全フレームを抱えたときの推定サイズ（総フレーム数 × 幅 × 高さ × 3）が
**256MiB** を超える場合は、自動で分割生成に切り替わる: 区間
（キーフレーム間）ごとにフレームを作って部分ファイルへ書き出し、
最後に ffmpeg で連結する。メモリ使用量は総フレーム数ではなく
区間の長さに比例するので、5 分・640x360・24fps（全フレームで
約 5GB）でも破綻しない。作られるフレーム列は従来経路と同一
（試験で確認済み）。CLI では `--seconds` を大きくするだけで
自動的に選ばれる。長さの上限は従来どおり 3600 秒。

## 手動作成と編集

AI に任せず、人が自分で作ることもできる。

- **手動作成**: 画像ファイル（PNG）を節目にしたい順に並べると、
  間を補完して動画になる。CLI の `--frames` と、画面の
  「手動で作る」（複数画像のアップロード）の両方から使える。
- **編集（画面）**: 生成した後、キーフレームの一覧で並べ替え・削除・
  追加ができ、区間ごとに長さ（秒）とつなぎ方（補完／ディゾルブ／
  カット）を変えて「再書き出し」できる。
- **編集（CLI）**: `--project` に渡す JSON で同じ指定ができる。

```json
{
  "frames": ["a.png", "b.png", "c.png"],
  "fps": 24,
  "segments": [
    {"seconds": 2.0, "transition": "inbetween"},
    {"seconds": 1.0, "transition": "dissolve"}
  ]
}
```

`frames` はプロジェクトファイルからの相対パスでも書ける。
`segments` を省くと各区間 1.0 秒・補完になる。つなぎ方は
`inbetween`（動きを追う補完）／ `dissolve`（重ねて溶かす）／
`cut`（補完せず切り替える）。

## 配布物

Release には、入手してそのまま実行できる zip（MovieMaker-v<版>.zip）を
添付している。中身は moviemaker パッケージと README・CHANGELOG・VERSION、
起動スクリプト（`moviemaker.sh` / `moviemaker.bat` が CLI、
`moviemaker-server.sh` / `moviemaker-server.bat` が画面）。
展開して起動スクリプトに指示やオプションを渡せばよい。要るのは
Python 3 と ffmpeg。zip のビルドは `python3 build_release.py`。

## キーフレームの出どころ（プロバイダ）

内蔵の `ProceduralProvider` は、指示の言葉（色・ボール／四角・空／海／
夕方／夜／雪・右から左 など）から場面を描く簡易な物で、画像生成
モデルではない。実モデルは `DiffusersProvider`
（`moviemaker/ai_provider.py`）が担当し、CLI の `--ai` で使う
（上記「実モデル生成（--ai）」参照）。どちらも差し替え口は
`moviemaker.provider` の `KeyframeProvider`
（`thumbnail` / `keyframes`）の形。
手持ちの画像を節目にしたいときは `FileProvider` が使える
（AtelIer が保存した工程の PNG もそのまま渡せる）。

## AtelIer との連携

絵は AtelIer が描き、MovieMaker はその絵を動画にする。AtelIer の
「動画用に書き出す」で作ったキーフレーム一式（形式 `atelier.keyframes.v1`、
manifest.json と工程の絵のフォルダ）を `--atelier` で指定すると、
工程の絵がそのままキーフレームになり、間を補完して描く過程の動画が
できる。最後のキーフレームは完成した絵そのもの（動画はその絵に着地
する）。一式の検査と読み込みは `moviemaker/atelier.py` が担う。

## 現在の限界

- 内蔵プロバイダ（`--ai` 無し）の絵は単純な図形の場面まで。
  本物の絵の生成は `--ai`（実モデル）を使う。
- 補完はブロック単位の動き推定なので、大きな変形・回転・遮蔽の
  境界では残像や滲みが出ることがある。
- PNG は 8bit・非インターレースのみ対応。
- 速度は純 Python 実装なり。補完の高速化（出力は不変）で CPU 時間は
  初期の約 1/6 になったが、大きな解像度・長い動画では相応にかかる。

## 試験

```sh
python -m unittest discover
```
