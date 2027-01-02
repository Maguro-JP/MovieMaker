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

## 取得アダプター（Devの開発検証用、まだUI未接続）

- 保存先と容量だけを確認：`python -m tools.longcat_dev.acquire_longcat_files --cache "<共有モデルフォルダー>"`。通信やフォルダー作成はしない。基盤版が既定。LoRA込みは `--profile with-lora`。
- 明示的に取得する場合のみ `--confirm-revision 03b55529b1d1d4045f5fbe14d65c8c6e8116b278` を追加。MovieMaker既存の取得処理を使い、容量・SHA-256が一致したファイルを採用する。既存の不一致ファイルは上書きしない。中断された通信内での再開に対応するが、終了後に未完成ファイルを持ち越すものではない。
- Linuxの試験は小容量の模擬通信と実ファイル書き込みで検査。公式重みの取得、Windowsでの取得、画面連携、生成・保存・再生は未確認。

## 取得ウィンドウ（Dev）

`python -m tools.longcat_dev.download_window --cache "<共有モデルフォルダー>"`。
LoRAも検証対象にするには `--profile with-lora`。通常版のメニューには追加しない。
保存先と通信量を確認後にボタンを押した場合だけ取得する。「取得済みを確認」は通信しない。
照合後も、動画生成用モデルの選択や実行はできない。

## 実行環境の事前確認（Dev、重みは不要）

[公式コードの確認対象](https://github.com/meituan-longcat/LongCat-Video/tree/58eb336edc5c8c63389838727e40b8c18434e54e) とその依存関係を導入済みの環境で、MovieMaker リポジトリのルートから `python -m tools.longcat_dev.runtime_probe --backend flash2` を実行。別途導入済みの場合は `--backend xformers` も選択可能。GPU番号は `--device 0` が既定。パッケージの導入、モデル取得、分散初期化は行わない。

上流 Attention の読み込みと、選んだ演算器での小さい BF16 CUDA 演算を検査する。公式コードの Attention は BSA を無効にしてもモジュール読み込み時に Triton を経由する。PyTorch、CUDA、BF16、上流モジュール、演算・結果の問題を別の診断にする。成功でも、テキスト／画像条件、公式重み、VRAM、動画品質、Windows対応を確認した意味ではない。公式デモの起動には単GPUでも NCCL が必要で、[標準の Windows 版 PyTorch は NCCL 非対応](https://docs.pytorch.org/docs/2.6/distributed.html#backends-that-come-with-pytorch)。分散なしの本体起動は別途検証する。
