# 決めたこと

決定を 1 行ずつ残します。古くなった決定は消さず、「置き換え済み」と書いて新しい行を足します。

| 日付（日本時間） | 決めたこと | 理由 | 触る場所 | 選ばなかった案 |
|---|---|---|---|---|
| 2026-12-22 | NVIDIA の GPU が無い PC では、AI の準備を失敗で終えず、CPU 用の環境（`cpu-1.4`、CPU 版の PyTorch）を作る | 立ち絵の待機・AI 作画・相談は CPU で動くのに、環境を作れないために使えなかった | `moviemaker/gpu_setup.py`（`CPU_ENV_NAME`、`CPU_TORCH`、`CPU_CHECK`） | GPU 用の環境（CUDA 版、約 3.5 GB）を GPU の無い PC にも入れる。大きく、最後の確認（CUDA が使えること）も通らない |
| 2026-12-22 | AI 用の Python は、`MOVIEMAKER_AI_PYTHON`、`gpu-1.4`、`cpu-1.4`、`.venv-ai`、今の Python（配布版でない起動だけ）の順に探す。準備済みの印（`ready`）がある環境は、配布版でない起動でも使う | アプリ内の準備が成功しても、配布版でない起動では使われなかった | `moviemaker/ai_movie.py`（`AI_ENVS`、`managed_python`、`ai_python`） | 配布版だけが準備済みの環境を使う（これまでの動き） |
| 2026-12-22 | 画面の呼び名を「GPU の準備」から「AI の準備」に変える。スタートメニューの「MovieMaker GPU Setup」（`Setup-GPU.cmd`）は、GPU 用だけを作る物として残す | GPU の無い PC でも進められる準備になり、「GPU」と書くと自分には関係が無いと読まれる | `moviemaker/gpu_setup.py`、`moviemaker/getting_started.py`、案内の文（`ai_movie.py`、`chat.py`、`generate_ai.py`、`instruction.py`） | 呼び名を変えず、説明の文だけを足す |
| 2026-12-22 | AI 用の環境が無いまま AI の作成を頼まれたら、エラーで終えずに準備を始めるかを聞き、準備が済んだら続きから作る。聞く窓と準備の画面は処理を止めない形（`open`）で出す | 初めての人が、作成を押した直後に「AI 用 Python がありません」で終わっていた | `moviemaker/getting_started.py`（`needs_setup`、`offer_setup`）、`moviemaker/desktop.py`（`start_instruction`） | 聞かずに準備を始める。10〜30 分かかり数 GB を取得するので、同意なしには始めない |
| 2026-12-22 | 自分で用意した Python の PyTorch が CPU 版かどうかは、`torch/version.py` を読んで見分ける（その Python は起動しない） | 起動のたびに数秒かかる確認を避けつつ、CPU 版なのに動画モデルを最初から選んでしまうのを防ぐ | `moviemaker/getting_started.py`（`torch_build`、`ai_state`、`gpu_ready`） | その Python を起動して `torch.cuda.is_available()` を聞く |
| 2026-12-22 | 「AI の準備」を Windows で実際に最後まで動かす確認を CI に足す（`AI setup check`）。準備に関わるファイルを変えた PR でだけ走る | py ランチャー・uv.exe・cmd のスクリプトは手元の Linux で動かせず、実際に動くことを一度も確かめられていなかった。1 回 約 6〜8 分（Windows は 2 倍で数えられ、12〜16 分ぶん） | `.github/workflows/ai-setup-check.yml`、`tools/ai_setup_check.py` | 毎回の PR で走らせる（実行時間の枠を使いすぎる） |
| 2026-12-22 | 1.5.22 には、取り込みと試験が済んだ直し 10 件だけを入れ、残りの直しは次の版に回す | 使い始められない不具合（GPU が無い PC での準備、資料絵を使う短編）を先に届ける | `CHANGELOG.md`、`VERSION` | 全部の直しがそろうまで待って 1 回で出す（届くのが数時間遅れる） |
| 2026-12-22 | バグの帳簿の「担当」の欄は「担当-B-番号」と書き、モデルの名前を書かない | git に入る記録に、使った道具の名前を残さない | `docs/reports/bugs.md`（担当を立てたあと、コミットの前に直す） | 道具が書いた名前のまま残す |
| 2026-12-22 | `.cmd` の行末の CR は、`git diff --check` の誤りとして数えない | CRLF の `.cmd` を直すたびに、出す前の検査が正しい行で落ちていた。改行そのものは変えない | `.gitattributes` | すべての `.cmd` を `text eol=crlf` で CRLF にそろえる（配布物の改行が変わるので、別の作業にする） |
| 2026-12-22 | 出す前の検査（precheck）は、main を取り込んだコミットを `--base` に渡して動かす | 作業ブランチは main をマージで取り込むので、`origin/main..HEAD` には取り込み済みの古いコミットが残り続け、今回の変更ではない行で検査が落ちる。差分の中身は main との差分と同じ | 検査の呼び出し（`precheck.py --base <main を取り込んだコミット>`） | 作業ブランチを main から作り直す（force push が要るので、確認を取ってから行う） |
