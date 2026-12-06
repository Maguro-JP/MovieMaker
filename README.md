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
モデルではない。実モデルを繋ぐときは `moviemaker.provider` の
`KeyframeProvider`（`thumbnail` / `keyframes`）を実装して差し替える。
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

- 内蔵プロバイダの絵は単純な図形の場面まで。本物の絵の生成は
  プロバイダ差し替えが前提。
- 補完はブロック単位の動き推定なので、大きな変形・回転・遮蔽の
  境界では残像や滲みが出ることがある。
- PNG は 8bit・非インターレースのみ対応。
- 速度は純 Python 実装なり。補完の高速化（出力は不変）で CPU 時間は
  初期の約 1/6 になったが、大きな解像度・長い動画では相応にかかる。

## 試験

```sh
python -m unittest discover
```
