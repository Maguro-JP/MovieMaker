"""Bind Dev runtime UI to the verified acquisition and staged installer."""
from pathlib import Path
from hunyuan15_fetch_runtime import acquire
from hunyuan15_runtime_dialog import RuntimeDialog


def setup_dialog(wheelhouse, sources, sizes, install_verified, *, parent=None,
                 opener=None, disk_usage=None):
    # Copy the bundled configuration once, so the download and install agree
    # even if the caller subsequently replaces a catalog entry.
    sources = {name: dict(record) for name, record in sources.items()}
    sizes = dict(sizes)
    if not sources or sources.keys() != sizes.keys():
        raise ValueError("ランタイムの固定一覧と容量一覧が一致しません。")
    if any(type(n) is not int or n <= 0 for n in sizes.values()):
        raise ValueError("ランタイムの固定容量が不正です。")
    expected = {name: record["sha256"] for name, record in sources.items()}
    wheelhouse = Path(wheelhouse).absolute()
    options = {} if disk_usage is None else {"disk_usage": disk_usage}

    def fetch(**kwargs):
        return acquire(wheelhouse, sources, sizes=sizes, opener=opener,
                       **options, **kwargs)

    def install(lock):
        if lock != expected:
            raise ValueError("取得済みパッケージが固定一覧と一致しません。")
        return install_verified(wheelhouse, dict(expected))

    return RuntimeDialog(fetch, install, sum(sizes.values()), parent=parent)
