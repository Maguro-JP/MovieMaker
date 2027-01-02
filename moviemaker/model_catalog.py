"""モデル一覧の説明。配布元と、本アプリで使える状態は独立に管理する。"""
from dataclasses import dataclass


@dataclass(frozen=True)
class CatalogEntry:
    purpose: str
    label: str
    availability: str
    summary: str
    source: str | None = None
    revision: str | None = None
    model_id: str | None = None
    retired: bool = False  # 新しくは勧めない物。取得してある PC の一覧にだけ出す
    # 選ぶときに見比べる項目。一覧の行と、下の説明に出す。空の項目は出さない
    suits: str = ""  # 向いている使い方
    needs: str = ""  # 要る PC（行にも出すので短く書く）
    size: int = 0  # 初めて取得する人が通信するバイト数。取得の一覧と同じ値にする（test_model_choice が確かめる）
    terms: str = ""  # 利用条件
    tags: tuple[str, ...] = ()  # 一覧で見比べ、絞り込む語。TAGS の語を、TAGS の順に書く


# availability に書く、確かめた所。後の物ほど、確かめた範囲が広い。確かめていない範囲を、使えるように見せないために分ける
FETCHED_ONLY = "取得と照合まで（このアプリの動画作成には使えません）"
UNTRIED = "取得と、動かす道具への渡し方まで（動画は、まだ 1 本も作って確かめていません）"
CODE_CHECKED = "取得と、小さいモデルでの作成まで（GPU の実機での画質と時間は未確認）"
MADE_ON_CPU = "取得と、本物のモデルでの作成まで（GPU なし）"


# タグの語と、画面に並べる順。意味は docs/models.md。ほかの項目と食い違うタグは、test_model_choice が見つける
TAGS = ("お勧め", "文章から", "資料絵から", "GPU 不要", "NVIDIA の GPU", "VRAM 8 GB〜", "VRAM 12 GB〜", "メモリー 8 GB〜",
        "形が崩れにくい", "軽い", "時間がかかる", "ダウンロード不要", "商用可", "条件を確認", "ほかのアプリ用", "古い")


ENTRIES = (
    CatalogEntry("素材編集・MP4", "モデルなし", "すぐ使える",
                 "PNGやAtelIerの工程を読み込んで、動画を編集・プレビュー・書き出しできます。ダウンロード不要。",
                 tags=("GPU 不要", "ダウンロード不要")),
    CatalogEntry("動画生成（テキスト→動画）", "Wan 2.2 T2V A14B", CODE_CHECKED,
                 "文章だけから、動作まで動かして作る動画モデルです。チャットと短編で使います。参照画像は不要です。公開されている動画モデルの中では、形が崩れにくい物です。日本語の指示には、一覧の「OPUS-MT ja-en」も要ります（足りなければ、作るときにまとめて取得します）。",
                 "https://huggingface.co/QuantStack/Wan2.2-T2V-A14B-GGUF/tree/73eafba53a1a8f29254e4c77f92e74ea27d7cd6f",
                 "73eafba53a1a8f29254e4c77f92e74ea27d7cd6f", "wan22-a14b",
                 suits="人や物が動く動画。GPU のある PC では、これがお勧めです",
                 needs="NVIDIA の GPU（VRAM 12 GB 以上を推奨）", size=33_645_035_623,
                 terms="Apache License 2.0",
                 tags=("お勧め", "文章から", "NVIDIA の GPU", "VRAM 12 GB〜", "形が崩れにくい", "商用可")),
    CatalogEntry("動画生成（テキスト→動画）", "Wan 2.1 T2V 1.3B (Diffusers)", CODE_CHECKED,
                 "チャットの文章専用モデルです。参照画像は不要です。CUDA 版 PyTorch が必要です。日本語の指示には取得済み翻訳モデルが必要です。Comfy用の形式とは別です。",
                 "https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B-Diffusers/tree/0fad780a534b6463e45facd96134c9f345acfa5b",
                 "0fad780a534b6463e45facd96134c9f345acfa5b", "wan21-diffusers", retired=True,
                 suits="前に取得した人の、軽い動画",
                 needs="NVIDIA の GPU", size=28_928_887_859,
                 terms="Apache License 2.0",
                 tags=("文章から", "NVIDIA の GPU", "商用可", "古い")),
    CatalogEntry("動画生成（画像→動画）", "Wan 2.2 TI2V 5B (Diffusers)", CODE_CHECKED,
                 "チャット用の一式です。参照画像が必要です。Comfy用の単体ファイルとは別です。",
                 "https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B-Diffusers/tree/b8fff7315c768468a5333511427288870b2e9635",
                 "b8fff7315c768468a5333511427288870b2e9635", "wan22-diffusers", retired=True,
                 suits="前に取得した人の、資料絵を動かす動画",
                 needs="NVIDIA の GPU", size=34_201_418_400,
                 terms="Apache License 2.0",
                 tags=("資料絵から", "NVIDIA の GPU", "商用可", "古い")),
    CatalogEntry("動画生成（画像→動画）", "Wan 2.2 I2V A14B", CODE_CHECKED,
                 "選んだ資料絵を最初のコマにして、文章のとおりに動かす動画モデルです。チャットで使います。Wan VACE の約 10 倍の大きさで、形が崩れにくくなります。"
                 "文を読む部品は Wan 2.2 T2V A14B と同じなので、どちらかを取得してあれば、残りの約 22 GB だけを取得します。日本語の指示には、一覧の「OPUS-MT ja-en」も要ります（足りなければ、作るときにまとめて取得します）。",
                 "https://huggingface.co/QuantStack/Wan2.2-I2V-A14B-GGUF/tree/6c6717459277b9cd1f72579d78a0fd62a79e57dc",
                 "6c6717459277b9cd1f72579d78a0fd62a79e57dc", "wan22-i2v-a14b",
                 suits="手元の資料絵を動かす動画。GPU のある PC では、これがお勧めです",
                 needs="NVIDIA の GPU（VRAM 12 GB 以上を推奨）", size=33_648_312_423,
                 terms="Apache License 2.0",
                 tags=("お勧め", "資料絵から", "NVIDIA の GPU", "VRAM 12 GB〜", "形が崩れにくい", "商用可")),
    CatalogEntry("動画生成（画像→動画）", "MiniMax H3", UNTRIED,
                 "お試しです。選んだ資料絵を最初のコマにして、文章のとおりに動かす、いちばん大きい動画モデルです。チャットで使います。"
                 "PC のメモリーは 32 GB 以上を勧めます。モデル（約 44.6 GB）と、動かす道具（約 1 GB）を取得します。日本語の指示には、一覧の「OPUS-MT ja-en」も要ります（足りなければ、作るときにまとめて取得します）。",
                 "https://huggingface.co/Comfy-Org/MiniMax-H3/tree/7361244d1a5a44bb6d1b3e72b9b2fe3d7bba968e",
                 "7361244d1a5a44bb6d1b3e72b9b2fe3d7bba968e", "minimax-h3",
                 suits="手元の資料絵を動かす動画の、新しいモデルを試すとき",
                 needs="NVIDIA の GPU（VRAM 8 GB 以上を推奨）", size=45_574_720_941,
                 terms="MiniMax H3 の利用条件。米国、EU、英国、韓国では使えません。使う前に、条件を確かめてください",
                 tags=("資料絵から", "NVIDIA の GPU", "VRAM 8 GB〜", "条件を確認")),
    CatalogEntry("動画生成（画像→動画）", "Wan VACE 1.3B (Diffusers)", CODE_CHECKED,
                 "チャットではNVIDIA GPU用です。短編と動画編集のCPU試作でも使います。参照画像が必要です。日本語の指示には取得済み翻訳モデルが必要です。実GPU生成は未検証です。",
                 "https://huggingface.co/Wan-AI/Wan2.1-VACE-1.3B-diffusers/tree/ec4d2cb062b548996b179d493fdd05340de702a1",
                 "ec4d2cb062b548996b179d493fdd05340de702a1", "vace13-diffusers",
                 suits="手元の資料絵を、動きの説明どおりに動かす動画",
                 needs="NVIDIA の GPU", size=19_037_105_642,
                 terms="Apache License 2.0",
                 tags=("資料絵から", "NVIDIA の GPU", "商用可")),
    CatalogEntry("AI 作画", "SD-Turbo", MADE_ON_CPU,
                 "「設定を選んで作成」から利用できます。チャットの生成モデル「AI 作画」でも使います。初回は日本語の翻訳モデルを含め約 3 GB。1 枚の絵を描き、奥行きに合わせたカメラの動きで動画にします。",
                 "https://huggingface.co/stabilityai/sd-turbo/tree/b261bac6fd2cf515557d5d0707481eafa0485ec2",
                 "b261bac6fd2cf515557d5d0707481eafa0485ec2", "sd-turbo",
                 suits="景色や静物を、カメラの動きで見せる動画。GPU の無い PC では、これがお勧めです",
                 needs="GPU なしで動く", size=2_581_650_789,
                 terms="商用で使うときは、公式配布元の条件を確かめてください",
                 tags=("お勧め", "文章から", "GPU 不要", "軽い", "条件を確認")),
    CatalogEntry("AI 作画の「きれいな絵」", "NitroFusion2（Z-Image-Turbo）", MADE_ON_CPU,
                 "AI 作画の絵を、顔や体の形が崩れにくいモデルで描きます。1 枚に 4〜10 分ほどかかります（PC の速さで変わります）。メモリーが 8 GB 以上ある PC 用で、GPU は要りません。"
                 "描けなかったときのために、SD-Turbo（約 2.6 GB）も要ります。足りない PC と、取得していない PC では、これまでどおり SD-Turbo で描きます。",
                 "https://huggingface.co/ChenDY/NitroFusion2/tree/31614c6fc9ef01ebb74d5ca99b830b277d876b02",
                 "31614c6fc9ef01ebb74d5ca99b830b277d876b02", "fine-picture",
                 suits="人や動物の形を崩したくない、AI 作画の絵",
                 needs="GPU なしで動く（メモリー 8 GB 以上）", size=7_643_168_689,
                 terms="Apache License 2.0",
                 tags=("文章から", "GPU 不要", "メモリー 8 GB〜", "形が崩れにくい", "時間がかかる", "商用可")),
    CatalogEntry("日本語の指示の翻訳", "OPUS-MT ja-en", MADE_ON_CPU,
                 "日本語の指示を、この PC の中で英語に直します。絵や動画のモデルは英語の指示で動くので、日本語で指示するときは、どの生成モデルでも使います。足りなければ、作るときにまとめて取得します。",
                 "https://huggingface.co/Xenova/opus-mt-ja-en/tree/1a906cfaaf7c8f4193f67f5885c082aa6dbd9d16",
                 "1a906cfaaf7c8f4193f67f5885c082aa6dbd9d16", "translator",
                 suits="日本語で書いた指示",
                 needs="GPU なしで動く", size=217_410_829,
                 terms="Apache License 2.0。元のモデルの配布元には CC BY 4.0 ともあるので、再配布するときは条件を確かめてください",
                 tags=("GPU 不要", "軽い", "条件を確認")),
    CatalogEntry("短編の脚本と、作る前の相談", "Qwen3 0.6B", MADE_ON_CPU,
                 "短編の脚本の案と、チャットの「相談」の返事を書く、小さい文章モデルです。ほかの作り方では使いません。足りなければ、使うときに取得します。",
                 "https://huggingface.co/Qwen/Qwen3-0.6B/tree/c1899de289a04d12100db370d81485cdf75e47ca",
                 "c1899de289a04d12100db370d81485cdf75e47ca", "writer",
                 suits="短編の脚本を AI に書かせるときと、「相談」を使うとき",
                 needs="GPU なしで動く", size=1_519_182_365,
                 terms="Apache License 2.0",
                 tags=("GPU 不要", "軽い", "商用可")),
    CatalogEntry("動画生成（画像→動画）", "LTX-Video 0.9.5 (Diffusers)", CODE_CHECKED,
                 "LTX-2.5とは別の2Bモデルです。参照画像が必要です。取得後に選択できます。Windows GPUでの生成は未検証です。",
                 "https://huggingface.co/Lightricks/LTX-Video-0.9.5/tree/e58e28c39631af4d1468ee57a853764e11c1d37e",
                 "e58e28c39631af4d1468ee57a853764e11c1d37e", "ltx-diffusers", retired=True,
                 suits="前に取得した人の、資料絵を動かす動画",
                 needs="NVIDIA の GPU", size=25_390_818_694,
                 terms="公式配布元の条件を確かめてください",
                 tags=("資料絵から", "NVIDIA の GPU", "条件を確認", "古い")),
    CatalogEntry("動画生成（テキスト／画像→動画）", "Wan 2.2 TI2V 5B (Comfy用)", FETCHED_ONLY,
                 "ComfyUI など、ほかのアプリで使う形式です。取得しても、このアプリの動画作成には使えません。文章から動画を作るには「Wan 2.2 T2V A14B」を取得してください。",
                 "https://huggingface.co/Comfy-Org/Wan-2.2",
                 "5df3a4a3ed0628002308022198249dbbbd045d09", "wan22-files", retired=True,
                 suits="ComfyUI など、ほかのアプリ",
                 size=18_144_966_705,
                 terms="Apache License 2.0",
                 tags=("商用可", "ほかのアプリ用", "古い")),
)
