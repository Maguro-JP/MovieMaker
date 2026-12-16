"""モデル一覧の説明。配布元と、本アプリで使える状態は独立に管理する。"""
from dataclasses import dataclass

from .video_backends import (
    DEFAULT_BACKEND, HUNYUAN_I2V, HUNYUAN_T2V, MINIMAX_H3_LOCAL, MINIMAX_H3_TEXT, WAN21_T2V,
)


@dataclass(frozen=True)
class CatalogEntry:
    purpose: str
    label: str
    availability: str
    summary: str
    source: str | None = None
    revision: str | None = None
    model_id: str | None = None


ENTRIES = (
    CatalogEntry("素材編集・MP4", "モデルなし", "すぐ使える",
                 "PNGやAtelIerの工程を読み込んで、動画を編集・プレビュー・書き出しできます。ダウンロード不要。"),
    CatalogEntry("画像キーフレーム", "Stable Diffusion 1.5", "既存CLI向け",
                 "節目の静止画を作るモデルです。動画の全フレームを生成するモデルではありません。別の生成AI環境が必要です。",
                 "https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5"),
    CatalogEntry("動画生成（テキスト→動画）", "Wan 2.1 T2V 1.3B", "MovieMaker未検証",
                 "モデルはアプリ内で取得可能。試験用の文章生成は832×480・33フレーム固定。Windows/NVIDIAでの実生成は未確認です。",
                 "https://huggingface.co/Comfy-Org/Wan-2.1",
                 model_id=WAN21_T2V),
    CatalogEntry("動画生成（テキスト／画像→動画）", "Wan 2.2 TI2V 5B", "MovieMaker未検証",
                 "ComfyUI専用のオフロード例はVRAM 8 GBが目安。モデル3点は約18.1 GB。アプリ内で取得できますが、MovieMakerでの生成動作は未確認です。",
                 "https://huggingface.co/Comfy-Org/Wan-2.2",
                 "5df3a4a3ed0628002308022198249dbbbd045d09", DEFAULT_BACKEND),
    CatalogEntry("動画生成（文章→動画）", "HunyuanVideo 1.5 480p T2V", "実験・実生成未確認",
                 "文章入力用。アプリ内でモデルを取得できます。Windows/NVIDIAでの実生成は未確認です。",
                 "https://huggingface.co/tencent/HunyuanVideo-1.5", model_id=HUNYUAN_T2V),
    CatalogEntry("動画生成（画像→動画）", "HunyuanVideo 1.5 480p I2V Distilled", "実験・実生成未確認",
                 "参照画像と文章を使用。アプリ内でモデルを取得できます。Windows/NVIDIAでの実生成は未確認です。",
                 "https://huggingface.co/tencent/HunyuanVideo-1.5", model_id=HUNYUAN_I2V),
    CatalogEntry("動画生成（文章→動画・音声）", "MiniMax H3 Base T2V", "実験・実生成未確認",
                 "画像なしの文章入力。画像入力用と同じモデルを使い、アプリ内で取得できます。Windows/NVIDIAでの実生成は未確認です。",
                 model_id=MINIMAX_H3_TEXT),
    CatalogEntry("動画生成（画像→動画・音声）", "MiniMax H3 Base I2V", "実験・実生成未確認",
                 "参照画像と文章を使用。文章入力用と同じモデルを使い、アプリ内で取得できます。Windows/NVIDIAでの実生成は未確認です。",
                 model_id=MINIMAX_H3_LOCAL),
    CatalogEntry("動画生成（テキスト／画像→動画）", "LTX-2.5", "新しい候補・MovieMaker未検証",
                 "2026年8月公開。メーカーのWindows用ランタイムではFP8対応GPUでVRAM約9 GiBからですが、約72 GBのモデル一式と別の条件があります。配布元の利用条件への同意が必要です。",
                 "https://huggingface.co/Lightricks/LTX-2.5"),
)
