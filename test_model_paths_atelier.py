"""MM-133-1: MovieMaker の模型の保存先が AtelIer の設定に追随することの確認試験。

AtelIer の正本は places.json の model_dir（atelier/files/paths.py の
chosen_model_dir）。AtelIer 自身の優先順位は「設定で選んだ所 > LLM_HOME >
Windows の既定」で、MovieMaker も同じ順で同じ場所を見なければならない。
"""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from moviemaker.model_paths import shared_hub_dir


def write_places(home: Path, model_dir: str) -> Path:
    places = home / "places.json"
    places.write_text(json.dumps({"model_dir": model_dir}), encoding="utf-8")
    return places


class AtelierFollowTest(unittest.TestCase):
    def test_follows_the_dir_chosen_in_atelier_settings(self):
        with TemporaryDirectory() as tmp:
            home = Path(tmp) / "atelier-data"
            home.mkdir()
            models = Path(tmp) / "my-models"
            write_places(home, str(models))
            env = {"ATELIER_HOME": str(home)}
            self.assertEqual(shared_hub_dir(env, windows=False),
                             str(models / "huggingface"))

    def test_follows_when_the_chosen_dir_changes(self):
        with TemporaryDirectory() as tmp:
            home = Path(tmp) / "atelier-data"
            home.mkdir()
            env = {"ATELIER_HOME": str(home)}
            first = Path(tmp) / "models-a"
            second = Path(tmp) / "models-b"
            write_places(home, str(first))
            self.assertEqual(shared_hub_dir(env, windows=False),
                             str(first / "huggingface"))
            write_places(home, str(second))
            self.assertEqual(shared_hub_dir(env, windows=False),
                             str(second / "huggingface"))

    def test_atelier_choice_wins_over_llm_home(self):
        """AtelIer 自身と同じ優先順位（選んだ所 > LLM_HOME）。"""
        with TemporaryDirectory() as tmp:
            home = Path(tmp) / "atelier-data"
            home.mkdir()
            models = Path(tmp) / "chosen"
            write_places(home, str(models))
            env = {"ATELIER_HOME": str(home), "LLM_HOME": str(Path(tmp) / "env-home")}
            self.assertEqual(shared_hub_dir(env, windows=False),
                             str(models / "huggingface"))

    def test_windows_paths_from_a_places_file(self):
        with TemporaryDirectory() as tmp:
            places = write_places(Path(tmp), r"E:\Models")
            self.assertEqual(
                shared_hub_dir({}, windows=True, places_file=places),
                r"E:\Models\huggingface")

    def test_falls_back_when_atelier_setting_is_absent_or_broken(self):
        with TemporaryDirectory() as tmp:
            home = Path(tmp) / "atelier-data"
            home.mkdir()
            env = {"ATELIER_HOME": str(home), "LLM_HOME": str(Path(tmp) / "env-home")}
            # places.json が無い
            self.assertEqual(shared_hub_dir(env, windows=False),
                             str(Path(tmp) / "env-home" / "huggingface"))
            # model_dir が空（既定に戻した状態）
            write_places(home, "")
            self.assertEqual(shared_hub_dir(env, windows=False),
                             str(Path(tmp) / "env-home" / "huggingface"))
            # JSON が壊れている
            (home / "places.json").write_text("{broken", encoding="utf-8")
            self.assertEqual(shared_hub_dir(env, windows=False),
                             str(Path(tmp) / "env-home" / "huggingface"))


if __name__ == "__main__":
    unittest.main()
