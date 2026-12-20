"""Open MovieMaker's shared download window for Wan Animate 2 in Dev only."""
from __future__ import annotations

import argparse

from PySide6.QtWidgets import QApplication

from moviemaker.model_download_view import DownloadProfile, ModelDownloadView

from . import model_files as animate


def download_profile():
    def download(**kwargs):
        animate.download(**kwargs)
        return len(animate.FILES)

    def verify(cache, *, cancel=None):
        return sum(row.status == "verified" for row in animate.verify(cache, cancel=cancel))

    return DownloadProfile(
        title="Wan Animate 2（Dev・標準INT8）",
        description="参照画像と動作動画を使うモデルです。ここでは取得・照合のみ。"
                    "MovieMakerでの動画生成にはまだ使えません。",
        revision=animate.REVISION,
        total_bytes=animate.TOTAL_BYTES,
        file_count=len(animate.FILES),
        snapshot_root=animate.snapshot_root,
        download=download,
        verify=verify,
        terms_url=f"https://huggingface.co/{animate.REPOSITORY}/tree/{animate.REVISION}",
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", help="共有モデルの保存先")
    args = parser.parse_args(argv)
    app = QApplication.instance() or QApplication([])
    view = ModelDownloadView(cache=args.cache, profile=download_profile())
    view.exec()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
