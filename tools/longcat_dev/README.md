# LongCat-Video：公式ファイルの事前確認（Dev、生成未対応）

[公式基盤版の固定レポジトリ](https://huggingface.co/meituan-longcat/LongCat-Video/tree/03b55529b1d1d4045f5fbe14d65c8c6e8116b278)。
音声駆動のAvatar系列とは別。Devのみの検査で、通常版の選択欄や設定は変えない。

- 内訳のみ：`python tools/longcat_dev/check_longcat_files.py --profile base`
- LoRA込みの内訳：`python tools/longcat_dev/check_longcat_files.py --profile with-lora`
- 手元にある一式を検査：上記コマンドに `--verify <モデルフォルダー>` を追加。全対象ファイルを読み、容量とSHA-256を確認するため時間がかかる。通信や書き換えはしない。

基盤22件は77,577,229,713 B。高速化／高精細化のLoRA 2件を加えると83,309,785,777 B。
ファイル検査の成功を、公式重みでの推論やWindows対応とは扱わない。
公式デモは単GPUでもNCCLを初期化するため、標準Windows向けには独立した起動経路の検証が必要。
動画の生成・保存・再生まで実機で確認するまで、Releaseには含めない。
