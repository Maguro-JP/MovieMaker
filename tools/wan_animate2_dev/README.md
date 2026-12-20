# Wan Animate 2（Dev）

キャラ画像＋動きの参照動画を使う別系統。元画像だけの動画生成には使わない。
[Comfy公式テンプレート固定版](https://github.com/Comfy-Org/workflow_templates/blob/eabca39e45ea28b45ebba760e0d39aad3433acfb/templates/video_wan_animate2.json)
の標準INT8経路で実際にロードする5ファイルを
[配布元固定版](https://huggingface.co/Comfy-Org/Wan-Animate-2/tree/e7181fe1896b7f2ce34120d1a3663413548240d7)
のLFSメタデータ（容量・SHA-256）で固定。合計25,645,113,843 B（約25.65 GB／23.88 GiB）。
既存のWan DiffusersやWan 2.2 Comfy用のフォルダーには入れない。

取得処理と単独の取得ウィンドウはDev専用。呼び出しの
`confirmed_revision` が一致しなければ通信しない。確認後の取得はMovieMaker共通の
照合・再開・上書き拒否を利用する。`verify` はオフラインでファイルを照合する。
製品UI、モデルを動かすエンジン、Windows/NVIDIA生成、正式Releaseには未接続。
他の重みの組み合わせは未評価。比較動画ではなく純粋な生成結果を保存する方針は #27。

## Dev取得ウィンドウ

`python -m tools.wan_animate2_dev.download_window --cache "<共有モデルの保存先>"`
で既存の取得ウィンドウを開く。チェックボックスで取得条件を確認するまで取得は無効。
「取得済みを確認」は通信せず、取得が完了しても通常版でモデルを選択・生成できるわけではない。
