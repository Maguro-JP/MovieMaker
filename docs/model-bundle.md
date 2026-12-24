# 同梱のモデルの一式

最初の動画に要る 4 つのモデルを、インストーラーに入れて配るための仕組みです。利用者の PC で取得させると、回線、プロキシ、配布元の遮断のどれか 1 つで止まり、最初の動画を作れないためです。

いまの配布では、入れていません。アプリが、最初の作成のときに取得します。入れるかどうかは、`moviemaker/bundled_models.py` の `BUNDLE_MODELS` だけで決まり、`release-windows.yml` と `ai-bundle-check.yml` の両方がこれを見ます。入れる設定で一式を取れないときは、モデルの入っていないインストーラーを黙って出さずに、止めます。

| 置き場（インストール先の `models`） | 中身 | 元の物と許諾 |
|---|---|---|
| `sd-turbo` | 絵を描く SD-Turbo。文を読む部品と絵を描く部品は 8 ビット | stabilityai/sd-turbo。Stability AI Community License |
| `opus-mt-ja-en` | 日本語の指示を英語にする OPUS-MT の ONNX | Helsinki-NLP/opus-mt-ja-en。Apache-2.0（配布元のリポジトリの記載は CC-BY 4.0） |
| `rife422lite.onnx` | コマの間を作る RIFE 4.22 lite の ONNX | hzwer/Practical-RIFE。MIT |
| `realesr-general-x4v3.pth` | 絵を拡大する Real-ESRGAN | xinntao/Real-ESRGAN。BSD-3-Clause |

許諾の全文と、手を加えた所の説明は、`licenses/` にあります。`licenses/Notice.txt` は一式に付ける説明で、一式にも同じ物が入ります。

## 固定のタグに置く理由

モデルは、アプリの版と別の Release（タグ `models-1`）に 1 つのファイルで置き、リリースの手順はそこから取ります。アプリを出すたびに配布元から取って作ると、配布元の物が消えるか変わった日に、アプリを配れなくなります。

中身の大きさと照合の値は `moviemaker/bundled_models.py` の `_FILES` にあり、作るとき、取るとき、アプリが使うときに、同じ一覧で見ます。

## 作って置く手順

同じタグの中身は、あとから差し替えません。前の版のアプリを作り直せなくなるためです。

1. 空きが約 8 GB ある PC で、AI 用の Python を用意します。Windows では `python tools/build_ai_python.py dist/ai-python` で作れます。
2. その Python に `onnx==1.24.0` を足します。配布する一式には足さず、別の場所（`pip install --target build/onnx onnx==1.24.0`）に入れて、`PYTHONPATH` で渡します。
3. `python tools/build_models.py make` を動かします。配布元から約 3 GB を取得し、`dist/models` に作って、`_FILES` と照合します。
4. `python tools/build_models.py pack` を動かします。`dist/models-1.tar` ができます（約 1.83 GB）。
5. 作ったファイルだけで動くかを確かめます。`python tools/build_models.py fetch dist/check --archive dist/models-1.tar`
6. Release に置きます。
   ```
   gh release create models-1 dist/models-1.tar --title "同梱のモデル 1" --notes-file licenses/Notice.txt --latest=false
   ```
   `--latest=false` を外すと、利用者が見る「最新のリリース」が、アプリではなくモデルになります。
7. `python tools/build_models.py fetch dist/check` で、置いた物を取って照合します。

## 入れる配布に切り替えるとき

1. 上の手順で、`models-1` を Release に置きます。置く前に切り替えると、リリースの手順が「Fetch the models」の段で止まります。
2. `BUNDLE_MODELS` を `True` にします。
3. README を、入っている物に合わせて直します。どちらかだけを変えると、`test_bundled_models.py` が落ちます。
   - 始め方の 3 番: 「できた動画が、その場で再生されます。インストーラーに AI の部品とモデルが入っているので、最初の動画は、取得も準備もせずに、インターネットにつながっていなくても作れます。」
   - 同梱の部品の説明: 「AI 作画のモデルと日本語の翻訳モデルも入っています。」
   - モデルの容量、補間と超解像の取得、「モデルの重みは、インストーラーと配布 ZIP に含めません。」の文
   - SD-Turbo の許諾: インストーラーには重みを 8 ビットにして入れていること（`licenses/Notice.txt` へのリンク）
4. `CHANGELOG.md` に、取得なしで最初の動画を作れるようになったことを書きます。

画面の文は、入っている物を見て変わるので、直しません。

## モデルを替えるとき

1. `tools/build_models.py` を直し、`make` を動かします。前と違う物ができると、新しい一覧を出して止まります。
2. 一覧を `_FILES` に写し、`TAG` の番号を上げます。
3. 絵と訳が悪くなっていないかを、前の物と同じ指示で比べます。
4. 上の手順で、新しいタグに置きます。前のタグは消しません。
