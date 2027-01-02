"""Launch MovieMaker's existing download window for Kandinsky in Dev only."""
from __future__ import annotations

import argparse

from PySide6.QtWidgets import QApplication

from moviemaker import video_model_store as store
from moviemaker.model_download_view import DownloadProfile, ModelDownloadView

from . import acquire_model as kandinsky


def download_profile():
    rows = kandinsky.files()

    def download(**kwargs):
        return len(kandinsky.acquire(**kwargs))

    def verify(cache, *, cancel=None):
        root = kandinsky.snapshot_root(cache)
        return sum(store._check(root, row, cancel).status == "verified" for row in rows)

    return DownloadProfile(
        title="Kandinsky 6 Lite Distill（Dev）",
        description="公式ファイルの取得と照合のみです。"
                    "MovieMakerでの動画生成にはまだ使えません。",
        revision=kandinsky.REVISION,
        total_bytes=sum(row.size for row in rows),
        file_count=len(rows),
        snapshot_root=kandinsky.snapshot_root,
        download=download,
        verify=verify,
        terms_url=f"https://huggingface.co/{kandinsky.REPOSITORY}/tree/{kandinsky.REVISION}",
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
