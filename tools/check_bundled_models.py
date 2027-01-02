"""インストールした先の models に、翻訳・補間・超解像のモデルがそろい、アプリがそれを使い、取り直しを求めないことを確かめる。

モデルの置き場は空で、環境変数は無い場所を指す PC を模す。絵を描くモデルは大きくて入れられないので、取得を求めるのは、それだけになる。
作成そのものは、tools/full_check.ps1 が、入れたアプリの画面から確かめる。

使い方: python tools/check_bundled_models.py インストールした場所
インストールした場所には、ai-python と models がある。PySide6 の使える Python で動かす。
"""
import argparse
import os
from pathlib import Path
import sys
import tempfile
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("place", type=Path)
    place = parser.parse_args().place.resolve()
    from moviemaker import bundled_ai, bundled_models
    with tempfile.TemporaryDirectory(prefix="moviemaker 確認 ") as folder:
        nowhere = str(Path(folder) / "無い場所")
        for name in [name for name in os.environ if name.startswith(("MOVIEMAKER_", "HF_"))]:
            del os.environ[name]
        os.environ.update(HF_HOME=nowhere, LLM_HOME=nowhere, TORCH_HOME=nowhere, LOCALAPPDATA=str(Path(folder) / "local"))
        with (mock.patch.object(bundled_ai, "folder", return_value=place / bundled_ai.FOLDER),
              mock.patch.object(bundled_models, "folder", return_value=place / bundled_models.FOLDER)):
            broken = [name for name in bundled_models.KEYS if not bundled_models.ready(name)]
            if broken:
                raise SystemExit(f"同梱のモデルを使えません: {broken}")
            from moviemaker import first_setup
            asked = [item.key for item in first_setup.Plan(None).items]
            if asked != ["fine"]:
                raise SystemExit(f"絵を描くモデルのほかにも、取得を求めています: {asked}")
    print("同梱のモデルは 3 つとも使えます。取得を求めるのは、絵を描くモデルだけです。")


if __name__ == "__main__":
    main()
