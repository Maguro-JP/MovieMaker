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


ENTRIES = (
    CatalogEntry("素材編集・MP4", "モデルなし", "すぐ使える",
                 "PNGやAtelIerの工程を読み込んで、動画を編集・プレビュー・書き出しできます。ダウンロード不要。"),
    CatalogEntry("動画生成（テキスト→動画）", "Wan 2.2 T2V A14B", "取得候補・GPU未検証",
                 "文章だけから、動作まで動かして作る動画モデルです。チャットと短編で使います。参照画像は不要です。NVIDIA の GPU が必要で、VRAM は 12 GB 以上を勧めます。日本語の指示には取得済み翻訳モデルが必要です。",
                 "https://huggingface.co/QuantStack/Wan2.2-T2V-A14B-GGUF/tree/73eafba53a1a8f29254e4c77f92e74ea27d7cd6f",
                 "73eafba53a1a8f29254e4c77f92e74ea27d7cd6f", "wan22-a14b"),
    CatalogEntry("動画生成（テキスト→動画）", "Wan 2.1 T2V 1.3B (Diffusers)", "取得候補・GPU未検証",
                 "チャットの文章専用モデルです。参照画像は不要です。CUDA 版 PyTorch が必要です。日本語の指示には取得済み翻訳モデルが必要です。Comfy用の形式とは別です。",
                 "https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B-Diffusers/tree/0fad780a534b6463e45facd96134c9f345acfa5b",
                 "0fad780a534b6463e45facd96134c9f345acfa5b", "wan21-diffusers", retired=True),
    CatalogEntry("動画生成（画像→動画）", "Wan 2.2 TI2V 5B (Diffusers)", "取得候補・GPU未検証",
                 "チャット用の一式です。参照画像が必要です。Comfy用の単体ファイルとは別です。",
                 "https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B-Diffusers/tree/b8fff7315c768468a5333511427288870b2e9635",
                 "b8fff7315c768468a5333511427288870b2e9635", "wan22-diffusers", retired=True),
    CatalogEntry("動画生成（画像→動画）", "Wan VACE 1.3B (Diffusers)", "取得候補・GPU未検証",
                 "チャットではNVIDIA GPU用です。短編と動画編集のCPU試作でも使います。参照画像が必要です。日本語の指示には取得済み翻訳モデルが必要です。実GPU生成は未検証です。",
                 "https://huggingface.co/Wan-AI/Wan2.1-VACE-1.3B-diffusers/tree/ec4d2cb062b548996b179d493fdd05340de702a1",
                 "ec4d2cb062b548996b179d493fdd05340de702a1", "vace13-diffusers"),
    CatalogEntry("AI 作画", "SD-Turbo", "CPU で生成可能",
                 "「設定を選んで作成」から利用できます。チャットの生成モデル「AI 作画」でも使います。初回は日本語の翻訳モデルを含め約 3 GB。1 枚の絵を描き、奥行きに合わせたカメラの動きで動画にします。",
                 "https://huggingface.co/stabilityai/sd-turbo/tree/b261bac6fd2cf515557d5d0707481eafa0485ec2",
                 "b261bac6fd2cf515557d5d0707481eafa0485ec2", "sd-turbo"),
    CatalogEntry("AI 作画の「きれいな絵」", "NitroFusion2（Z-Image-Turbo）", "CPU で生成可能",
                 "AI 作画の絵を、顔や体の形が崩れにくいモデルで描きます。1 枚に 4〜10 分ほどかかります（PC の速さで変わります）。メモリーが 16 GB 以上ある PC 用で、GPU は要りません。"
                 "描けなかったときのために、SD-Turbo（約 2.6 GB）も要ります。足りない PC と、取得していない PC では、これまでどおり SD-Turbo で描きます。",
                 "https://huggingface.co/ChenDY/NitroFusion2/tree/31614c6fc9ef01ebb74d5ca99b830b277d876b02",
                 "31614c6fc9ef01ebb74d5ca99b830b277d876b02", "fine-picture"),
    CatalogEntry("動画生成（画像→動画）", "LTX-Video 0.9.5 (Diffusers)", "取得候補・GPU未検証",
                 "LTX-2.5とは別の2Bモデルです。参照画像が必要です。取得後に選択できます。Windows GPUでの生成は未検証です。",
                 "https://huggingface.co/Lightricks/LTX-Video-0.9.5/tree/e58e28c39631af4d1468ee57a853764e11c1d37e",
                 "e58e28c39631af4d1468ee57a853764e11c1d37e", "ltx-diffusers", retired=True),
    CatalogEntry("動画生成（テキスト／画像→動画）", "Wan 2.2 TI2V 5B (Comfy用)", "このアプリでは使えない形式",
                 "ComfyUI など、ほかのアプリで使う形式です。取得しても、このアプリの動画作成には使えません。文章から動画を作るには「Wan 2.2 T2V A14B」を取得してください。",
                 "https://huggingface.co/Comfy-Org/Wan-2.2",
                 "5df3a4a3ed0628002308022198249dbbbd045d09", "wan22-files", retired=True),
)
