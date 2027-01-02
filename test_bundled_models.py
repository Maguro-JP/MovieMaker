"""同梱のモデル（翻訳、補間、超解像）: 取得なしで使えること、使う順、壊れたときと入れ直したあとの動き、配布の条件の表示。

一式は、ファイルの一覧だけ本物と同じ形にした、数バイトの偽物をその場で作る。通信は、呼ばれたら落ちるようにする。
"""
import dataclasses
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tarfile
import tempfile
import unittest
from unittest import mock

sys.argv = ["mm"]
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PySide6.QtWidgets import QApplication, QLabel

APP = QApplication.instance() or QApplication(["mm"])

from moviemaker import (ai_movie, bundled_models, first_setup, getting_started, key_motion, model_download_view,  # noqa: E402
                        model_repair, portrait, translator_model_store, video_preflight)

ROOT = Path(__file__).resolve().parent
PROMPT = "夕焼けの砂浜を犬が走る"
REAL = bundled_models._FILES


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
        # MiniMax H3 の動かない PC にする。動く PC では、初めの生成モデルが H3 に替わる（動かす PC の OS と空きに任せない）
        self.enterContext(mock.patch("moviemaker.minimax_h3.WINDOWS", False))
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
                                 dict(dict(engine="own", prompt=PROMPT), **config))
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
    def titles(self, engine=None):
        return [item.profile.title for item in first_setup.Plan(engine).items]

    def test_only_the_model_that_draws_is_asked_for(self):
        self.assertEqual(first_setup.Plan(None).engine, "turbo")
        self.assertEqual(self.titles(), [model_download_view.fine_profile().title])
        self.assertEqual(self.titles("wan14"), [model_download_view.wan_a14b_profile().title])

    def test_settings_left_by_other_software_change_nothing(self):
        self.nowhere()
        self.assertEqual(self.titles("wan14"), [model_download_view.wan_a14b_profile().title])
        self.assertEqual(self.worker()["MOVIEMAKER_TRANSLATOR"], str(self.place / "opus-mt-ja-en"))

    def test_every_model_is_handed_over_and_the_hub_is_closed(self):
        env = self.worker()
        self.assertEqual({key: env.get(key) for key in bundled_models.KEYS.values()},
                         {"MOVIEMAKER_TRANSLATOR": str(self.place / "opus-mt-ja-en"),
                          "MOVIEMAKER_RIFE": None, "MOVIEMAKER_SHARPEN": str(self.place / "realesr-general-x4v3.pth")})
        for engine in ("rife", "rife_check"):
            env = self.worker(engine=engine, prompt="")
            self.assertEqual((env["MOVIEMAKER_RIFE"], env["HF_HUB_OFFLINE"]), (str(self.place / "rife422lite.onnx"), "1"))

    def test_the_picture_model_reads_japanese_by_itself(self):
        self.assertNotIn("MOVIEMAKER_TRANSLATOR", self.worker(engine="fine"))

    def test_an_english_text_does_not_need_the_translator(self):
        self.assertNotIn("MOVIEMAKER_TRANSLATOR", self.worker(prompt="a dog"))

    def test_other_models_can_still_be_fetched(self):
        self.assertNotIn("HF_HUB_OFFLINE", self.worker(engine="wan"))

    def test_the_download_window_says_the_model_is_already_there(self):
        self.assertIn("取得しなくても使えます", model_download_view.translator_profile().description)
        with mock.patch.object(bundled_models, "folder", return_value=None):
            self.assertNotIn("取得しなくても", model_download_view.translator_profile().description)

    def test_checking_the_model_between_frames_does_not_promise_a_download(self):
        seen = []
        with mock.patch.object(ai_movie, "run_process"), mock.patch.object(ai_movie, "ai_python", return_value="python"):
            ai_movie.rife_ready(self.root, lambda: None, lambda *said: seen.append(said), True)
        self.assertNotIn(ai_movie.RIFE_CHECKING, [detail for _, detail in seen])


class OrderTest(Case):
    def own(self):
        """利用者が自分で用意した、中身のそろった置き場。環境変数の名前と、場所。"""

        onnx = bytes([0x3a, 4]) + b"abcd"  # 1 つの項目だけの ONNX
        files = {"opus/onnx/encoder_model.onnx": onnx, "opus/onnx/decoder_model.onnx": onnx,
                 "opus/source.spm": onnx, "opus/target.spm": onnx, "opus/vocab.json": b"{}",
                 "rife.onnx": b"rife", "sharpen.pth": b"sharpen"}
        mine = self.root / "自分のモデル"
        for name, data in files.items():
            (mine / name).parent.mkdir(parents=True, exist_ok=True)
            (mine / name).write_bytes(data)
        self.enterContext(mock.patch.object(key_motion, "CHECKSUM", hashlib.sha256(b"rife").hexdigest()))
        self.enterContext(mock.patch.dict(portrait.SR_MODELS, general=(*portrait.SR_MODELS["general"][:2], hashlib.sha256(b"sharpen").hexdigest())))
        places = {"MOVIEMAKER_TRANSLATOR": mine / "opus",
                  "MOVIEMAKER_RIFE": mine / "rife.onnx", "MOVIEMAKER_SHARPEN": mine / "sharpen.pth"}
        os.environ.update({key: str(place) for key, place in places.items()})
        return places

    def used(self, key):
        return self.worker(engine="rife" if key == "MOVIEMAKER_RIFE" else "own").get(key)

    def test_a_whole_folder_chosen_by_the_user_comes_first(self):
        for key, place in self.own().items():
            self.assertEqual(self.used(key), str(place))

    def test_a_folder_with_anything_missing_or_cut_short_is_not_used(self):
        """1 つずつ、消す・途中で切る。どれでも、同梱の物で作れる。同梱が無ければ、取得を案内する。"""
        inside = {place.relative_to(self.place).parts[0]: place for place in self.place.iterdir()}
        bundled = {"MOVIEMAKER_TRANSLATOR": inside["opus-mt-ja-en"],
                   "MOVIEMAKER_RIFE": inside["rife422lite.onnx"], "MOVIEMAKER_SHARPEN": inside["realesr-general-x4v3.pth"]}
        for key, place in self.own().items():
            files = [place] if place.is_file() else [path for path in place.rglob("*") if path.is_file()]
            self.assertTrue(files)
            for path in files:
                data = path.read_bytes()
                for how in ("無い", "途中まで", "空"):
                    with self.subTest(path.name, how=how):
                        path.unlink() if how == "無い" else path.write_bytes(b"" if how == "空" else data[:-1])
                        self.assertEqual(self.used(key), str(bundled[key]))
                    path.write_bytes(data)
            self.assertEqual(self.used(key), str(place))

    def test_without_the_bundle_a_folder_cut_short_asks_for_the_download(self):
        import shutil
        shutil.rmtree(self.place)
        words = self.own()["MOVIEMAKER_TRANSLATOR"]
        titles = lambda: [item.profile.title for item in first_setup.Plan("wan14").items]
        self.assertNotIn(model_download_view.translator_profile().title, titles())
        (words / "vocab.json").unlink()
        self.assertIn(model_download_view.translator_profile().title, titles())
        self.assertNotIn("MOVIEMAKER_TRANSLATOR", self.worker())

    def test_a_folder_broken_inside_says_which_setting_to_remove(self):
        """大きさも形も合っていて、中身だけが壊れた物は、読むまで分からない。止まった文に、次にすることを足す。"""
        place = self.own()["MOVIEMAKER_TRANSLATOR"]
        script, folder = self.root / "worker.py", self.root / "work"
        folder.mkdir()
        script.write_text("import json, sys\nsys.stdin.readline()\nprint(json.dumps(['model_broken', '']))\n"
                          "print(json.dumps(['エラー', 'Error while deserializing']))\nsys.exit(1)\n", encoding="utf-8")
        with self.assertRaises(RuntimeError) as caught:
            ai_movie.run_process([sys.executable, str(script)], folder, lambda: None, lambda *_: None, dict(engine="own", prompt=PROMPT))
        for word in ("Error while deserializing", "MOVIEMAKER_TRANSLATOR", str(place), "この環境変数を消して"):
            self.assertIn(word, str(caught.exception))

    def test_the_bundle_comes_before_a_fetched_copy(self):
        self.fetch(translator_model_store)
        self.assertEqual(self.worker()["MOVIEMAKER_TRANSLATOR"], str(self.place / "opus-mt-ja-en"))

    def test_a_missing_file_goes_back_to_the_download(self):
        (self.place / "opus-mt-ja-en" / "vocab.json").unlink()
        self.nowhere()
        os.environ["LLM_HOME"] = str(self.root / "models")
        self.assertIn(model_download_view.translator_profile().title, [item.profile.title for item in first_setup.Plan("wan14").items])
        root = self.fetch(translator_model_store)
        self.assertEqual(self.worker()["MOVIEMAKER_TRANSLATOR"], str(root))

    def test_running_from_the_source_keeps_the_old_way(self):
        with mock.patch.object(bundled_models, "folder", return_value=None):
            self.assertEqual(len(first_setup.Plan("wan14").items), 2)
            os.environ["MOVIEMAKER_TRANSLATOR"] = str(self.root / "誤り")
            self.assertEqual(self.worker()["MOVIEMAKER_TRANSLATOR"], str(self.root / "誤り"))  # 指定の誤りを、そのまま伝える


class BrokenTest(Case):
    def damage(self, name):
        path = self.place / name
        path.write_bytes(path.read_bytes()[:-1] + b"?")  # 大きさは同じ
        return path

    def test_a_broken_model_is_told_and_fetched_next_time_until_reinstalled(self):
        name, title = "opus-mt-ja-en/onnx/decoder_model.onnx", model_download_view.translator_profile().title
        titles = lambda: [item.profile.title for item in first_setup.Plan("wan14").items]
        path = self.damage(name)
        text = model_repair.repair(dict(engine="own", prompt=PROMPT), self.worker())
        self.assertIn("同梱のモデル", text)
        self.assertIn("入れ直しても直ります", text)
        self.assertIn(title, titles())
        self.assertTrue(path.is_file())  # 同梱の物は、動かしたり消したりしない
        # 入れ直したファイルは、更新時刻まで前と同じになる
        about = path.stat()
        path.write_bytes(name.encode())
        os.utime(path, ns=(about.st_atime_ns, about.st_mtime_ns))
        (self.place / bundled_models.INSTALLED).write_text("[models]\nat=" + name, encoding="utf-8")
        self.assertNotIn(title, titles())

    def test_a_broken_small_model_is_not_used(self):
        self.damage("realesr-general-x4v3.pth")
        self.damage("rife422lite.onnx")
        self.assertNotIn("MOVIEMAKER_SHARPEN", self.worker())
        self.assertNotIn("MOVIEMAKER_RIFE", self.worker(engine="rife"))

    def test_a_sound_bundle_is_not_blamed(self):
        self.assertEqual(model_repair.repair(dict(engine="own", prompt=PROMPT), self.worker()), "")


class ListTest(unittest.TestCase):
    """一覧の中身と、それを読む側の決まり。"""

    def test_the_reader_and_the_list_agree(self):
        by_name = {item.path: item for item in REAL}
        self.assertEqual(by_name["rife422lite.onnx"].sha256, key_motion.BUILT)
        self.assertEqual(by_name["realesr-general-x4v3.pth"].sha256, portrait.SR_MODELS["general"][2])
        self.assertLess(sum(item.size for item in REAL), 2 << 30)

    def test_the_licenses_travel_with_the_models(self):
        folder = ROOT / "licenses"
        notice = (folder / "Notice.txt").read_text(encoding="utf-8")
        for name in ("RIFE.txt", "OPUS-MT.txt", "Real-ESRGAN.txt"):
            self.assertIn(name, notice)
            self.assertTrue((folder / name).is_file())
        self.assertIn("MIT License", (folder / "RIFE.txt").read_text(encoding="utf-8"))
        words = (folder / "OPUS-MT.txt").read_text(encoding="utf-8")
        self.assertIn("Apache License", words)
        self.assertIn("CC-BY 4.0", words)

    def test_one_setting_decides_whether_the_models_go_in(self):
        """入れるかどうかは bundled_models.BUNDLE_MODELS だけで決まり、どちらのワークフローも、取れなかったときに黙って飛ばさない。"""
        said = subprocess.run([sys.executable, str(ROOT / "tools/build_models.py"), "setting"], capture_output=True, text=True, check=True)
        self.assertEqual(said.stdout.strip(), f"BUNDLE_MODELS={str(bundled_models.BUNDLE_MODELS).lower()}")
        for name in ("release-windows.yml", "ai-bundle-check.yml"):
            with self.subTest(name):
                text = (ROOT / ".github/workflows" / name).read_text(encoding="utf-8")
                self.assertIn("python tools/build_models.py setting >> $env:GITHUB_ENV", text)
                step = next(part for part in text.split("\n      - ") if "tools/build_models.py fetch" in part)
                self.assertIn("if: env.BUNDLE_MODELS == 'true'", step)
                self.assertNotIn("continue-on-error", text)
                self.assertIn('if ($env:BUNDLE_MODELS -eq "true") { $options += "/DModels=', text)
                self.assertIn('-Models:($env:BUNDLE_MODELS -eq "true")', text)
        self.assertIn(r'DestDir: "{app}\models"', (ROOT / "installer/moviemaker.iss").read_text(encoding="utf-8-sig"))

    def test_the_readme_says_what_the_installer_really_holds(self):
        text = (ROOT / "README.md").read_text(encoding="utf-8")
        for words in ("日本語の翻訳モデルも入っています",):
            self.assertEqual(words in text, bundled_models.BUNDLE_MODELS, words)

    def guide(self):
        with (mock.patch.object(getting_started, "ai_state", return_value=("cpu", "")),
              mock.patch.object(getting_started, "needs_setup", return_value=False)):
            guide = getting_started.GettingStarted(None)
        self.addCleanup(guide.deleteLater)
        return "\n".join(label.text() for label in guide.findChildren(QLabel))

    def test_the_credit_is_on_the_screens(self):
        with tempfile.TemporaryDirectory() as temp:
            for place in (None, Path(temp) / "models"):  # ソースからの起動と、モデルを入れない版
                with self.subTest(place), mock.patch.object(bundled_models, "folder", return_value=place):
                    text = self.guide()
                    self.assertNotIn("同梱のモデル", text)
                    self.assertNotIn("licenses フォルダー", text)
            (place / "licenses").mkdir(parents=True)
            with mock.patch.object(bundled_models, "folder", return_value=place):
                self.assertIn("licenses フォルダー", self.guide())


class ReleaseFileTest(unittest.TestCase):
    """Release に置いた 1 つのファイルの取得。"""

    def setUp(self):
        sys.path.insert(0, str(ROOT / "tools"))
        self.addCleanup(sys.path.remove, str(ROOT / "tools"))
        import build_models
        self.tool = build_models
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        source, self.whole = self.root / "a.bin", self.root / "whole.tar"
        source.write_bytes(b"abc" * 9000)
        with tarfile.open(self.whole, "w") as archive:
            archive.add(source, "a.bin")
        self.enterContext(mock.patch.object(build_models.time, "sleep"))
        self.enterContext(mock.patch.object(build_models, "check"))

    def serve(self, *answers):
        """answers の長さまでで切れる返事を、順に返す本物のサーバー。長さは、いつも全部の分を名乗る。"""
        from http.server import BaseHTTPRequestHandler, HTTPServer
        import threading
        data, left = self.whole.read_bytes(), list(answers)

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                self.send_response(200)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data[:left.pop(0)])

            def log_message(self, *_):
                """試験の出力に、受けた要求を並べない。"""
        server = HTTPServer(("127.0.0.1", 0), Handler)
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.enterContext(mock.patch.dict(os.environ, no_proxy="127.0.0.1", NO_PROXY="127.0.0.1"))
        self.enterContext(mock.patch.object(self.tool, "RELEASE", f"http://127.0.0.1:{server.server_port}/{{0}}.tar"))
        return left

    def test_a_download_cut_on_the_way_is_tried_again(self):
        left = self.serve(1000, 20000, None)
        self.tool.get(self.root / "models")
        self.assertEqual((self.root / "models" / "a.bin").read_bytes(), b"abc" * 9000)
        self.assertEqual(left, [])

    def test_a_download_that_is_always_cut_stops_with_the_reason(self):
        self.serve(1000, 1000, 1000)
        with self.assertRaises(SystemExit) as caught:
            self.tool.get(self.root / "models")
        self.assertIn("途中で切れました", str(caught.exception))

    def test_a_kept_file_cut_short_stops_with_the_reason(self):
        self.whole.write_bytes(self.whole.read_bytes()[:20000])
        with self.assertRaises(SystemExit) as caught:
            self.tool.get(self.root / "models", self.whole)
        self.assertIn("開けませんでした", str(caught.exception))


if __name__ == "__main__":
    unittest.main()
