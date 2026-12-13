# Wan2.2 TI2V 5B: 元絵入力のオフライン検証
この変更はI2Vの検証用です。UI、既定設定、実行経路、リリースは変えません。

## 固定した仕様
- [ComfyUI v0.48.0のWanノード](https://github.com/Comfy-Org/ComfyUI/blob/v0.48.0/comfy_extras/nodes_wan.py)と[公式TI2V 5Bテンプレート](https://github.com/Comfy-Org/workflow_templates/blob/main/templates/video_wan2_2_5B_ti2v.json)に従い、`LoadImage` の映像出力（0）を `Wan22ImageToVideoLatent.start_image` に接続する。T2Vは接続しない。
- 元絵を読み込んでRGBにした後、必要な外周だけを既存 `pad_original(..., edge=True)` で補完する。各軸を32の倍数にし、元絵は拡大・縮小・切り抜きしない。この候補の寸法上限832を超える場合は明示エラー。
- Wanノードは入力と生成寸法が異なると中央クロップ／バイリニア拡縮を行う。入力PNGとノード寸法を一致させる。

## 証拠
- MovieMaker #25の `49c8658` をベースに、`python -m unittest -v test_comfy_video.ImageConditioningPlanTest` 相当の2試験をLinux上でインメモリ実行。元絵のRGB全画素、外側の端色、I2Vリンク、リンク除去後のT2Vグラフ一致を確認。833px幅・高さは個別に拒否。
- 固定版の `Wan22ImageToVideoLatent.execute` と `common_upscale` をPyTorch CPUで実行（VAEだけ記録用スタブ）。PNGの再デコード後、480×288→480×288、512×224→512×224、277×503→288×512、719×319→736×320、113×191→192×192の5条件で、元絵領域のRGB全バイトが一致し、VAEへ渡した入力テンソルが条件画像と一致した。先頭の潜在時刻のノイズマスクは0、後続は1。T2Vにノイズマスクなし。

## アプリへ接続する前に
- 明示的な画像入力モード、専用セッションの `input/condition.png` への保存、固定版実機でのLoadImageとstart_image照会、画像あり／なしの独立した試験が必要。
- 動画出力の画素一致は保証しない。比較したのはVAEへ渡る前の条件画像。実VAE、Wan重み、GPU実生成、Windowsの実機動作、エンコード後の元絵保持は未確認。

## 専用ワーカーへの接続（デスクトップUI未接続）

`standalone_image_video` は文章専用入口と分離。無効な寸法は起動前に拒否し、補完したPNGだけをその実行専用のフォルダーに置く。固定ランタイムが画像を列挙し、Wanノードが画像入力を公開していることを確認してからキューへ登録する。出力は補完後の寸法で検査し、同名ファイルを置換しない。既存の文章専用ルートやUIは変更しない。公式CPU試験では同じ入力検証処理を使うが、GPU・モデル推論は行わない。
