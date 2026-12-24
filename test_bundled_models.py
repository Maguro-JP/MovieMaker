"""同梱のモデル: 取得なしで最初の動画に進めること、使う順、壊れたときと入れ直したあとの動き、配布の条件の表示。

一式は、ファイルの一覧だけ本物と同じ形にした、数バイトの偽物をその場で作る。通信は、呼ばれたら落ちるようにする。
"""
import dataclasses
import hashlib
import os
from pathlib import Path
import socket
import sys
import tempfile
import unittest
from unittest import mock

sys.argv = ["mm"]
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PySide6.QtWidgets import QApplication, QLabel

APP = QApplication.instance() or QApplication(["mm"])

from moviemaker import (ai_movie, bundled_models, first_setup, getting_started, key_motion, model_download_view,  # noqa: E402
                        model_repair, portrait, translator_model_store, turbo_model_store, video_preflight)

ROOT = Path(__file__).resolve().parent
PROMPT = "夕焼けの砂浜を犬が走る"
REAL = bundled_models._FILES
STABILITY = "This Stability AI Model is licensed under the Stability AI Community License, Copyright © Stability AI Ltd. All Rights Reserved"


class Case(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.enterContext(mock.patch.dict(os.environ))
        for name in list(os.environ):
            if name.startswith(("MOVIEMAKER_", "HF_")) or name in ("ATELIER_HOME", "TORCH_HOME"):
                os.environ.pop(name)
        os.environ.update(LLM_HOME=str(self.root / "models"), LOCALAPPDATA=str(self.root / "local"))
        self.place = self.root / "Program Files" / "MovieMaker" / "models"
        self.enterContext(mock.patch.object(bundled_models, "folder", return_value=self.place))
        small = []
        for item in REAL:
            data = item.path.encode()
            path = self.place / item.path
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
            small.append(dataclasses.replace(item, size=len(data), sha256=hashlib.sha256(data).hexdigest()))
        self.enterContext(mock.patch.object(bundled_models, "_FILES", tuple(small)))
        self.enterContext(mock.patch.object(getting_started, "ai_state", return_value=("cpu", "")))
        self.enterContext(mock.patch.object(getting_started, "needs_setup", return_value=False))
        self.enterContext(mock.patch.object(video_preflight, "known_blocked", return_value=""))
        self.enterContext(mock.patch.object(video_preflight, "nvidia_absent", return_value=False))
        self.enterContext(mock.patch("moviemaker.debuglog.write"))
        self.enterContext(mock.patch.object(socket.socket, "connect", side_effect=AssertionError("通信しました")))

    def worker(self, **config):
        """作成の処理に渡る環境変数。"""
        with mock.patch.object(ai_movie, "_run_once", return_value=False) as run:
            ai_movie.run_process([sys.executable], self.root, lambda: None, lambda *_: None,
                                 dict(dict(engine="turbo", prompt=PROMPT), **config))
        return run.call_args.args[2]

    def nowhere(self):
        lost = str(self.root / "無い場所")
        os.environ.update({name: lost for name in ("HF_HOME", "LLM_HOME", "TORCH_HOME", *bundled_models.KEYS.values())})

    def fetch(self, module):
        """アプリの置き場に取得した物があることにする。"""
        root = module.snapshot_root()
        files = tuple(dataclasses.replace(item, size=3, sha256=hashlib.sha256(b"abc").hexdigest()) for item in module._FILES)
        self.enterContext(mock.patch.object(module, "_FILES", files))
        for item in files:
            (root / item.path).parent.mkdir(parents=True, exist_ok=True)
            (root / item.path).write_bytes(b"abc")
        return root


class NoDownloadTest(Case):
    def test_the_first_movie_asks_for_nothing(self):
        plan = first_setup.Plan(None)
        self.assertEqual((plan.engine, plan.items), ("turbo", []))

    def test_settings_left_by_other_software_change_nothing(self):
        self.nowhere()
        self.assertEqual(first_setup.Plan(None).items, [])
        env = self.worker()
        self.assertEqual(env["MOVIEMAKER_TURBO"], str(self.place / "sd-turbo"))
        self.assertEqual(env["MOVIEMAKER_TRANSLATOR"], str(self.place / "opus-mt-ja-en"))
        self.assertEqual(env["HF_HUB_OFFLINE"], "1")

    def test_every_model_of_the_first_movie_is_handed_over_and_the_hub_is_closed(self):
        env = self.worker()
        self.assertEqual({key: env.get(key) for key in bundled_models.KEYS.values()},
                         {"MOVIEMAKER_TURBO": str(self.place / "sd-turbo"), "MOVIEMAKER_TRANSLATOR": str(self.place / "opus-mt-ja-en"),
                          "MOVIEMAKER_RIFE": None, "MOVIEMAKER_SHARPEN": str(self.place / "realesr-general-x4v3.pth")})
        self.assertEqual(env["HF_HUB_OFFLINE"], "1")
        for engine in ("rife", "rife_check"):
            env = self.worker(engine=engine, prompt="")
            self.assertEqual((env["MOVIEMAKER_RIFE"], env["HF_HUB_OFFLINE"]), (str(self.place / "rife422lite.onnx"), "1"))

    def test_an_english_text_does_not_need_the_translator(self):
        self.assertNotIn("MOVIEMAKER_TRANSLATOR", self.worker(prompt="a dog"))

    def test_other_models_can_still_be_fetched(self):
        self.assertNotIn("HF_HUB_OFFLINE", self.worker(engine="wan"))

    def test_the_download_windows_say_the_models_are_already_there(self):
        for profile in (model_download_view.turbo_profile, model_download_view.translator_profile):
            self.assertIn("取得しなくても使えます", profile().description)
            with mock.patch.object(bundled_models, "folder", return_value=None):
                self.assertNotIn("取得しなくても", profile().description)

    def test_the_words_do_not_promise_a_download(self):
        notes = "\n".join(first_setup.notes(first_setup.Plan(None)))
        self.assertNotIn("取得します", notes)
        seen = []
        with mock.patch.object(ai_movie, "run_process"), mock.patch.object(ai_movie, "ai_python", return_value="python"):
            ai_movie.rife_ready(self.root, lambda: None, lambda *said: seen.append(said), True)
        self.assertNotIn(ai_movie.RIFE_CHECKING, [detail for _, detail in seen])


class OrderTest(Case):
    def test_a_whole_folder_chosen_by_the_user_comes_first(self):
        mine = self.root / "自分のモデル"
        for name in ("model_index.json", *(f"{part}/{file}" for part in ("text_encoder", "unet", "vae") for file in ("config.json", "a.safetensors"))):
            (mine / name).parent.mkdir(parents=True, exist_ok=True)
            (mine / name).write_bytes(b"x")
        os.environ["MOVIEMAKER_TURBO"] = str(mine)
        self.assertEqual(self.worker()["MOVIEMAKER_TURBO"], str(mine))

    def test_the_bundle_comes_before_a_fetched_copy(self):
        self.fetch(turbo_model_store)
        self.assertEqual(self.worker()["MOVIEMAKER_TURBO"], str(self.place / "sd-turbo"))

    def test_a_missing_file_goes_back_to_the_download(self):
        next((self.place / "sd-turbo" / "unet").glob("*.safetensors")).unlink()
        self.nowhere()
        os.environ["LLM_HOME"] = str(self.root / "models")
        self.assertEqual([item.profile.title for item in first_setup.Plan(None).items],
                         [model_download_view.turbo_profile().title])
        root = self.fetch(turbo_model_store)
        env = self.worker()
        self.assertEqual(env["MOVIEMAKER_TURBO"], str(root))
        self.assertNotIn("HF_HUB_OFFLINE", env)

    def test_running_from_the_source_keeps_the_old_way(self):
        with mock.patch.object(bundled_models, "folder", return_value=None):
            self.assertEqual(len(first_setup.Plan(None).items), 2)
            os.environ["MOVIEMAKER_TURBO"] = str(self.root / "誤り")
            self.assertEqual(self.worker()["MOVIEMAKER_TURBO"], str(self.root / "誤り"))  # 指定の誤りを、そのまま伝える


class BrokenTest(Case):
    def damage(self, name):
        path = self.place / name
        path.write_bytes(path.read_bytes()[:-1] + b"?")  # 大きさは同じ
        return path

    def test_a_broken_model_is_told_and_fetched_next_time_until_reinstalled(self):
        for name, module, title in (("sd-turbo/vae/diffusion_pytorch_model.fp16.safetensors", turbo_model_store, "turbo_profile"),
                                    ("opus-mt-ja-en/onnx/decoder_model.onnx", translator_model_store, "translator_profile")):
            with self.subTest(name):
                path = self.damage(name)
                text = model_repair.repair(dict(engine="turbo", prompt=PROMPT), self.worker())
                self.assertIn("同梱のモデル", text)
                self.assertIn("入れ直しても直ります", text)
                self.assertEqual([item.profile.title for item in first_setup.Plan(None).items],
                                 [getattr(model_download_view, title)().title])
                self.assertTrue(path.is_file())  # 同梱の物は、動かしたり消したりしない
                # 入れ直したファイルは、更新時刻まで前と同じになる
                about = path.stat()
                path.write_bytes(name.encode())
                os.utime(path, ns=(about.st_atime_ns, about.st_mtime_ns))
                (self.place / bundled_models.INSTALLED).write_text("[models]\nat=" + name, encoding="utf-8")
                self.assertEqual(first_setup.Plan(None).items, [])

    def test_a_broken_small_model_is_not_used(self):
        self.damage("realesr-general-x4v3.pth")
        self.damage("rife422lite.onnx")
        self.assertNotIn("MOVIEMAKER_SHARPEN", self.worker())
        self.assertNotIn("MOVIEMAKER_RIFE", self.worker(engine="rife"))

    def test_a_sound_bundle_is_not_blamed(self):
        self.assertEqual(model_repair.repair(dict(engine="turbo", prompt=PROMPT), self.worker()), "")


class ListTest(unittest.TestCase):
    """一覧の中身と、それを読む側の決まり。"""

    def test_the_reader_and_the_list_agree(self):
        by_name = {item.path: item for item in REAL}
        self.assertEqual(by_name["rife422lite.onnx"].sha256, key_motion.BUILT)
        self.assertEqual(by_name["realesr-general-x4v3.pth"].sha256, portrait.SR_MODELS["general"][2])
        for item in turbo_model_store._FILES:  # 8 ビットにした 2 つのほかは、配布元の物のまま
            if "text_encoder/model" not in item.path and "unet/diffusion" not in item.path:
                self.assertEqual(by_name["sd-turbo/" + item.path].sha256, item.sha256, item.path)
        self.assertLess(sum(item.size for item in REAL), 2 << 30)

    def test_the_licenses_travel_with_the_models(self):
        folder = ROOT / "licenses"
        notice = (folder / "Notice.txt").read_text(encoding="utf-8")
        self.assertIn(STABILITY, notice)
        self.assertIn("modified", notice)
        self.assertIn("STABILITY AI COMMUNITY LICENSE AGREEMENT",
                      (folder / "Stability-AI-Community-License.txt").read_text(encoding="utf-8").upper())
        self.assertIn("MIT License", (folder / "RIFE.txt").read_text(encoding="utf-8"))
        words = (folder / "OPUS-MT.txt").read_text(encoding="utf-8")
        self.assertIn("Apache License", words)
        self.assertIn("CC-BY 4.0", words)

    def test_the_release_installs_the_models(self):
        workflow = (ROOT / ".github/workflows/release-windows.yml").read_text(encoding="utf-8")
        self.assertIn("tools/build_models.py fetch", workflow)
        self.assertIn("/DModels=", workflow)
        self.assertIn(r'DestDir: "{app}\models"', (ROOT / "installer/moviemaker.iss").read_text(encoding="utf-8-sig"))

    def test_the_credit_is_on_the_screens(self):
        self.assertIn("Powered by Stability AI", model_download_view.turbo_profile().description)
        with (mock.patch.object(getting_started, "ai_state", return_value=("cpu", "")),
              mock.patch.object(getting_started, "needs_setup", return_value=False)):
            guide = getting_started.GettingStarted(None)
        self.addCleanup(guide.deleteLater)
        self.assertIn("Powered by Stability AI", "\n".join(label.text() for label in guide.findChildren(QLabel)))


if __name__ == "__main__":
    unittest.main()
