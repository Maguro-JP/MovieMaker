# MovieMaker Dev: HunyuanVideo 1.5

通常版とは独立した検証用の画面です。通常版の設定・モデル・出力先をそのまま使用せず、専用フォルダーを指定します。公式 Windows インストーラーや正式 Release には含めていません。

- ビルド: リポジトリルートで `python -m PyInstaller --noconfirm tools/hunyuan_dev/MovieMaker-Hunyuan-Dev.spec`（PyInstaller、PySide6 が必要）。
- 配置: `dist/MovieMaker-Hunyuan-Dev` フォルダー全体が必要です。EXE だけを移動しないでください。
- Windows 起動: バンドル一式から `MovieMaker-Hunyuan-Dev.exe` を開く。既定の保存先は `%LOCALAPPDATA%\MovieMaker-Hunyuan-Dev`。通常版とは別です。必要なら `--runtime-root` で変更できます。
- 「準備画面を開く」で、公式CPython 3.12の登録先を現在の利用者、PC全体の順に調べ、CPython 3.12 x64として実行できるもののみ使用します。[Pythonの登録仕様](https://peps.python.org/pep-0514/)。検出できない場合は画面に [Windows向け公式ガイド](https://docs.python.org/3.12/using/windows.html) を表示し、準備後に同じボタンで再確認できます。未登録のPythonは `--python <絶対パス>` で選択できます。Python自体の自動取得、Windows以外での専用GPUセットアップは未対応です。
- モデル管理は専用ランタイム未設定でも開けます。文章用／画像用を個別に選択し、利用条件を確認してから取得します。ローカル状態の確認だけでは通信しません。
- `--check-bundle` は同梱の固定一覧と外部ワーカーを検査するだけで、モデル・ランタイムを取得しません。
- 正式配布前に、Windows での実インストール、NVIDIA GPU での公式重み取得、文章・画像の両経路を実生成・保存・再生まで確認してください。試験データの結果を実生成と混同しません。

### Dev版への動画ツール同梱

ビルド時に `MOVIEMAKER_DEV_MEDIA_DIR` に、信頼できる配布元の
`ffmpeg.exe` と `ffprobe.exe` が揃ったフォルダーの絶対パスを指定します
（Linuxでは拡張子なし）。再配布前に配布元のライセンスを確認してください。
2本はDev版の `media-tools` に入り、利用者がパスを入力する必要はありません。
Dev画面は起動条件の確認時に両方の実行ファイルを裏で起動して識別します。
通常版のインストーラーはFFmpegのみで、今回変更しません。

開発時は `--ffmpeg` と `--ffprobe` に両方の絶対パスを指定して上書きできます。
片方だけを指定した場合やファイルが見つからない場合、別の場所には切り替えません。
`--check-media` で動画ツール2本の起動だけを確認できます。



`--check-media-roundtrip` は同梱の動画ツールで、空白と日本語を含む一時パスに
合成6フレームのH.264を書き、FFprobeで全フレーム数・寸法・FPSを検査し、
FFmpegで画素へデコードして変化を確認します。GPUや公式モデルは使いません。
Windowsでは、配布予定と同じインストール済みファイルに対し、
PATHに別のFFmpegを置かず、引数を上書きせずに実行してください。

`--check-windows-package` は Windows で作った Dev パッケージの CPU 検査です。起動に使う CPython 3.12 x64 と、FFmpeg・FFprobeによる合成動画の書き出しと読み戻しを両方確認し、結果をJSONに出します。`--python` と `--ffmpeg` / `--ffprobe` で検査対象を明示できます。公式重み、GPU推論、インストーラーはこの検査の対象外です。

### CPython 3.14 の分離検査（開発用）

既存の準備画面は引き続き CPython 3.12 を使用します。別に用意した
Windows x64 の CPython 3.14 仮想環境に固定版の依存を入れた後、
その仮想環境の Python で次を実行できます。

```powershell
& "$slot\Scripts\python.exe" -I -B tools/hunyuan_dev/hunyuan15_cp314_imports.py --slot "$slot"
```

文章用・画像用の両パイプラインをオフラインで import できるか確認します。
GPUの検出、重みの読込、動画生成、ランタイムの選択状態の更新は行いません。

Windows Devで実験用の3.14を選ぶ場合だけ、`--dev-cp314 --python <Python 3.14 x64の絶対パス>` を指定します。準備画面から固定の依存を取得し、CUDA/BF16の検査に合格した専用環境だけを選択します。通常起動は引き続き3.12で、フォルダー・モデルの保存先・選択状態を共有しません。3.14が見つからない場合に3.12に切り替わることはありません。
