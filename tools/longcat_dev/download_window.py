"""Launch MovieMaker's existing download window for LongCat in Dev only."""
from __future__ import annotations

import argparse

from PySide6.QtWidgets import QApplication

from moviemaker import video_model_store as store
from moviemaker.model_download_view import DownloadProfile, ModelDownloadView

from . import acquire_longcat_files as longcat


def download_profile(profile="base"):
    rows = longcat.files(profile)

    def download(**kwargs):
        return len(longcat.acquire(profile=profile, **kwargs))

    def verify(cache, *, cancel=None):
        root = longcat.snapshot_root(cache)
        return sum(store._check(root, row, cancel).status == "verified" for row in rows)

    variant = "基盤＋LoRA" if profile == "with-lora" else "基盤モデル"
    return DownloadProfile(
        title=f"LongCat-Video（Dev・{variant}）",
        description="公式ファイルの取得と照合のみです。"
                    "MovieMakerでの動画生成にはまだ使えません。",
        revision=longcat.REVISION,
        total_bytes=sum(row.size for row in rows),
        file_count=len(rows),
        snapshot_root=longcat.snapshot_root,
        download=download,
        verify=verify,
        terms_url=f"https://huggingface.co/{longcat.REPOSITORY}/tree/{longcat.REVISION}",
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", help="共有モデルの保存先")
    parser.add_argument("--profile", choices=("base", "with-lora"), default="base")
    args = parser.parse_args(argv)
    app = QApplication.instance() or QApplication([])
    view = ModelDownloadView(cache=args.cache, profile=download_profile(args.profile))
    view.exec()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
