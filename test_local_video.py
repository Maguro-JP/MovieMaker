import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from dataclasses import replace

os.environ.setdefault("QT_QPA_PLATFORM","offscreen")
from PySide6.QtCore import QSettings
from moviemaker.desktop import Editor, create_application
from moviemaker.local_video import identify,configure


# 生成が読み込む重みの名前。別の名前だけのフォルダーは登録で断る
WEIGHTS={"text_encoder":"model.safetensors","transformer":"diffusion_pytorch_model.safetensors",
         "vae":"diffusion_pytorch_model.safetensors"}


class NativeVideo(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app=create_application()

    def setUp(self):
        temp=tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root=Path(temp.name).resolve()
        for name in ("tokenizer","scheduler","text_encoder","transformer","vae"):
            (self.root/name).mkdir()
            if name not in ("scheduler","tokenizer"):
                # 空（0 バイト）の重みは登録で断るので、中身のあるファイルを置く
                (self.root/name/WEIGHTS[name]).write_bytes(b"x")
        # 語彙と設定の無いフォルダーは登録で断るので、置いておく
        (self.root/"tokenizer/spiece.model").write_bytes(b"x")
        (self.root/"scheduler/scheduler_config.json").write_text("{}")

    def model(self,pipeline,transformer,channels):
        (self.root/"model_index.json").write_text(json.dumps(dict(_class_name=pipeline)))
        (self.root/"transformer/config.json").write_text(json.dumps(dict(_class_name=transformer,in_channels=channels)))
        return identify(self.root)

    def test_detect(self):
        self.assertEqual(self.model("WanPipeline","WanTransformer3DModel",48),"wan22")
        self.assertEqual(self.model("WanPipeline","WanTransformer3DModel",16),"wan")
        self.assertEqual(self.model("LTXPipeline","LTXVideoTransformer3DModel",128),"ltx")
        self.assertEqual(self.model("WanVACEPipeline","WanVACETransformer3DModel",16),"vace")
        with self.assertRaises(ValueError):
            configure(dict(model_path=str(self.root),engine="wan22"),{})
        (self.root/"vae"/WEIGHTS["vae"]).unlink()
        with self.assertRaises(ValueError):
            identify(self.root)

    def test_detect_ltx_condition(self):
        # LTX-Video 0.9.7 系の model_index.json は LTXConditionPipeline を指す。
        self.assertEqual(self.model("LTXConditionPipeline","LTXVideoTransformer3DModel",128),"ltx")
        env={}
        configure(dict(model_path=str(self.root),engine="ltx"),env)
        self.assertEqual(env,{"MOVIEMAKER_LTX":str(self.root)})
        # 部品の構成が違い、ワーカーが読めないものは通さない。
        for pipeline,transformer in (("LTXConditionPipeline","WanTransformer3DModel"),
                                     ("LTXLatentUpsamplePipeline","LTXVideoTransformer3DModel")):
            with self.subTest(pipeline=pipeline,transformer=transformer),self.assertRaises(ValueError):
                self.model(pipeline,transformer,128)

    def test_empty_weights_are_refused(self):
        # 取得が途中で止まった 0 バイトの重みを、生成の読み込みまで持ち越さない
        for pipeline,transformer,channels in (("LTXConditionPipeline","LTXVideoTransformer3DModel",128),
                                              ("LTXPipeline","LTXVideoTransformer3DModel",128),
                                              ("WanPipeline","WanTransformer3DModel",48),
                                              ("WanPipeline","WanTransformer3DModel",16),
                                              ("WanVACEPipeline","WanVACETransformer3DModel",16)):
            for component in ("transformer","vae","text_encoder"):
                with self.subTest(pipeline=pipeline,channels=channels,component=component):
                    weight=self.root/component/WEIGHTS[component]
                    weight.write_bytes(b"")
                    with self.assertRaises(ValueError) as caught:
                        self.model(pipeline,transformer,channels)
                    self.assertIn(component,str(caught.exception))
                    self.assertIn("0 バイト",str(caught.exception))
                    weight.write_bytes(b"x")
                    self.assertTrue(self.model(pipeline,transformer,channels))
        # 中身のある重みの横に空の重みがあっても、読み込める重みがあれば断らない
        (self.root/"vae/extra.safetensors").write_bytes(b"")
        self.assertEqual(self.model("LTXConditionPipeline","LTXVideoTransformer3DModel",128),"ltx")

    def test_explicit_text_encoder_missing_is_rejected_by_editor_and_preflight(self):
        self.model("LTXPipeline", "LTXVideoTransformer3DModel", 128)
        settings = QSettings(str(self.root / "prefs.ini"), QSettings.IniFormat)
        window = Editor(settings)
        self.addCleanup(window.deleteLater)
        config = self.root / "text_encoder" / "config.json"
        config.write_text(json.dumps({"transformers_weights": "not-present.safetensors"}))
        self.assertFalse(window._select_native_video_folder(str(self.root)))
        self.assertNotIn("native:" + str(self.root), window.video_folders)
        with self.assertRaisesRegex(ValueError, "text_encoder/not-present.safetensors"):
            configure(dict(engine="ltx", model_path=str(self.root)), {})
        (self.root / "text_encoder" / "not-present.safetensors").write_bytes(b"x")
        self.assertTrue(window._select_native_video_folder(str(self.root)))
        env = {}
        configure(dict(engine="ltx", model_path=str(self.root)), env)
        self.assertEqual(env, {"MOVIEMAKER_LTX": str(self.root)})

    def test_index_directory_is_rejected_by_editor_and_preflight(self):
        self.model("WanPipeline", "WanTransformer3DModel", 48)
        settings = QSettings(str(self.root / "shards.ini"), QSettings.IniFormat)
        window = Editor(settings)
        self.addCleanup(window.deleteLater)
        component = self.root / "transformer"
        valid = "chunk-1.safetensors"
        wrong = "chunk-2.safetensors"
        (component / valid).write_bytes(b"x")
        (component / wrong).mkdir()
        (component / "diffusion_pytorch_model.safetensors.index.json").write_text(json.dumps(
            {"metadata": {}, "weight_map": {"a": valid, "b": wrong}}))
        self.assertFalse(window._select_native_video_folder(str(self.root)))
        self.assertNotIn("native:" + str(self.root), window.video_folders)
        with self.assertRaisesRegex(ValueError, "transformer/chunk-2.safetensors"):
            configure(dict(engine="wan22", model_path=str(self.root)), {})
        (component / wrong).rmdir()
        (component / wrong).write_bytes(b"x")
        self.assertTrue(window._select_native_video_folder(str(self.root)))
        env = {}
        configure(dict(engine="wan22", model_path=str(self.root)), env)
        self.assertEqual(env, {"MOVIEMAKER_WAN22": str(self.root)})

    def test_broken_folder_chosen_by_the_user_still_asks_to_choose_a_folder(self):
        self.model("WanPipeline","WanTransformer3DModel",16)
        (self.root/"model_index.json").write_text("#"*20)
        with self.assertRaises(ValueError) as caught:
            configure(dict(model_path=str(self.root),engine="wan"),{})
        self.assertEqual(str(caught.exception),
                         "model_index.json と transformer/config.json のある Diffusers フォルダーを選んでください。")
        self.model("LTXPipeline","LTXVideoTransformer3DModel",128)
        with self.assertRaises(ValueError) as caught:
            configure(dict(model_path=str(self.root),engine="wan"),{})
        self.assertEqual(str(caught.exception),"選択したモデルの種類が変わっています。登録し直してください。")

    def test_folder_given_by_the_environment_variable_is_checked_before_loading(self):
        """環境変数で指定した場所が使えないときは、英語の読み込みエラーになる前に、変数の名前と場所を出して断る。"""
        name="MOVIEMAKER_WAN"
        def refused(value):
            with self.assertRaises(ValueError) as caught:
                configure(dict(engine="wan"),{name:value})
            return str(caught.exception)
        gone=str(self.root/"無い場所")
        for value in (gone,"wan-model",r"D:\models\wan"):
            with self.subTest(value=value):
                self.assertEqual(refused(value),f"環境変数 {name} に書かれたモデルの場所「{value}」がありません。"
                                 "正しい場所に直すか、この環境変数を消して、アプリを開き直してください。")
        self.model("LTXPipeline","LTXVideoTransformer3DModel",128)
        self.assertEqual(refused(str(self.root)),f"環境変数 {name} に書かれたモデル「{self.root}」は LTX-Video なので、Wan 2.1 の作成には使えません。"
                         "正しい場所に直すか、この環境変数を消して、アプリを開き直してください。")
        self.model("WanPipeline","WanTransformer3DModel",16)
        (self.root/"model_index.json").unlink()
        message=refused(str(self.root))
        self.assertTrue(message.startswith(f"環境変数 {name} に書かれたモデル「{self.root}」を使えません。model_index.json と"),message)
        self.assertTrue(message.endswith("この環境変数を消して、アプリを開き直してください。"),message)

    def test_usable_value_of_the_environment_variable_is_left_as_it_is(self):
        # Wan 2.2 の場所も指定できる。Hugging Face の名前（作った人/モデル）は、フォルダーではないので調べない
        for channels in (16,48):
            self.model("WanPipeline","WanTransformer3DModel",channels)
            env={"MOVIEMAKER_WAN":str(self.root)}
            configure(dict(engine="wan"),env)
            self.assertEqual(env,{"MOVIEMAKER_WAN":str(self.root)})
        for value in ("","someone/some-model"):
            env={"MOVIEMAKER_WAN":value}
            configure(dict(engine="wan"),env)
            self.assertEqual(env,{"MOVIEMAKER_WAN":value})
        # ほかの作り方と、画面で選んだフォルダーでは、この環境変数を使わない
        for engine in ("rife_check","turbo","ltx"):
            configure(dict(engine=engine),{"MOVIEMAKER_WAN":"/無い場所"})
        env={"MOVIEMAKER_WAN":"/無い場所"}
        self.model("WanPipeline","WanTransformer3DModel",16)
        configure(dict(engine="wan",model_path=str(self.root)),env)
        self.assertEqual(env,{"MOVIEMAKER_WAN":str(self.root)})

    def test_same_request(self):
        self.model("LTXPipeline","LTXVideoTransformer3DModel",128)
        settings=QSettings(str(self.root/"test.ini"),QSettings.IniFormat)
        w=Editor(settings)
        self.addCleanup(w.deleteLater)
        with patch.object(w,"start_instruction") as run:
            w.video_mode.setCurrentIndex(w.video_mode.findData("vace"))
            w.chat.input.setPlainText("4秒、体重を移して振り向く")
            w.sample_idle()
            original=run.call_args.args[0]
            self.assertEqual(original.engine,"vace")
            with patch("moviemaker.desktop.QFileDialog.getExistingDirectory",return_value=str(self.root)):
                w.change_weights()
            w.retry_video()
            other=run.call_args.args[0]
            self.assertEqual(other,replace(original,engine="ltx",model_path=str(self.root),destination=other.destination))
            env={}
            configure(vars(other),env)
            self.assertEqual(env,{"MOVIEMAKER_LTX":str(self.root)})
            reopened=Editor(settings)
            self.addCleanup(reopened.deleteLater)
            self.assertEqual(reopened.video_backend(),("ltx",str(self.root)))

    def test_switching_models_picks_the_size_again(self):
        # 寸法の決まりは生成モデルごとに違う（Wan 2.2 は 32 の倍数、VACE は 16 の倍数、LTX-Video は資料絵に合わせる）。
        # 前のモデルの寸法を持ち越さず、替えた先のモデルで作れる寸法になること。
        from PIL import Image
        from moviemaker.chat_video import request
        from moviemaker.generate_ai import wan_size
        from moviemaker.ltx_input import pad_reference
        w=Editor(QSettings(str(self.root/"switch.ini"),QSettings.IniFormat))
        self.addCleanup(w.deleteLater)
        def select(engine):
            w.video_mode.setCurrentIndex(w.video_mode.findData(engine))
            self.assertEqual(w.video_backend()[0],engine)
        engines=("wan22","vace","ltx")
        with patch.object(w,"start_instruction") as run:
            for dims in ((1920,1080),(1080,1920),(1024,1024),(1600,1200),(520,640)):
                ref=self.root/f"{dims[0]}x{dims[1]}.png"
                Image.new("RGB",dims,(90,120,150)).save(ref)
                for first in engines:
                    for second in engines:
                        for command in ("モデルを替えて再生成","再生成","同じ条件で生成"):
                            with self.subTest(dims=dims,first=first,second=second,command=command):
                                w.video_draft=None
                                w.artwork=str(ref)
                                select(first)
                                w.create_from_art("手を振る。3秒")
                                select(second)
                                w.chat_command(command)
                                new=run.call_args.args[0]
                                self.assertEqual(new.engine,second)
                                self.assertEqual(new.size,request(ref,"手を振る。3秒","out.mp4",engine=second).size)
                                if second=="wan22":
                                    self.assertEqual((new.size[0]%32,new.size[1]%32),(0,0))
                                elif second=="vace":
                                    self.assertEqual(wan_size(new.size,True),tuple(new.size))
                                else:
                                    self.assertEqual(pad_reference(Image.open(ref).convert("RGB"),new.size).size,new.size)

    def test_retry_explains_an_unreadable_reference(self):
        from PIL import Image
        w=Editor(QSettings(str(self.root/"broken.ini"),QSettings.IniFormat))
        self.addCleanup(w.deleteLater)
        ref=self.root/"reference.png"
        Image.new("RGB",(1920,1080)).save(ref)
        with patch.object(w,"start_instruction") as run:
            w.artwork=str(ref)
            w.video_mode.setCurrentIndex(w.video_mode.findData("vace"))
            w.create_from_art("手を振る。3秒")
            ref.write_bytes(b"not an image")
            run.reset_mock()
            with self.assertRaisesRegex(ValueError,"資料絵を読めません。"):
                w.retry_video()
            run.assert_not_called()

    def test_idle_request(self):
        from moviemaker.chat_video import request, sample
        from moviemaker.ai_movie import frame_count
        self.assertFalse(request(sample(),"右を向く","a.mp4",engine="vace").anchor)
        w = Editor(QSettings(str(self.root/"idle.ini"),QSettings.IniFormat))
        self.addCleanup(w.deleteLater)
        with patch.object(w,"start_instruction") as run:
            for engine, count in (("ltx",241),("vace",65)):
                w.video_mode.setCurrentIndex(w.video_mode.findData(engine))
                w.chat.input.clear()
                w.sample_idle()
                req = run.call_args.args[0]
                self.assertEqual(req.engine,engine)
                self.assertTrue(req.anchor)
                self.assertEqual(frame_count(engine,req.seconds),count)

    def test_review_seek(self):
        from moviemaker.playback import Playback
        from PySide6.QtWidgets import QPushButton
        view = Playback(str(self.root/"test.mp4"), None, temporary=False)
        self.addCleanup(view.deleteLater)
        view.show_review_points("要確認\n顔 1.44秒、足元 2.00秒")
        button = next(b for b in view.findChildren(QPushButton) if b.text()=="顔 1.44秒")
        button.setEnabled(True)
        with patch.object(view, "pause_at") as seek:
            button.click()
            seek.assert_called_once_with(1440)

    def test_60fps(self):
        from moviemaker.chat_video import request, sample, output_fps
        from moviemaker.key_motion import video_timing
        req = request(sample(),"10秒の待機","out.mp4",engine="ltx")
        self.assertEqual(req.fps,60)
        self.assertEqual(output_fps("30 FPS"),30)
        with self.assertRaises(ValueError):
            output_fps("59.94fps")
        positions = list(video_timing(600,241))
        self.assertEqual(len(positions),600)
        self.assertEqual(positions[:4],[(0,0),(0,.4),(0,.8),(1,.2)])
        self.assertEqual(positions[-1],(239,.6))
        self.assertEqual(sum(t==0 for _,t in positions),120)

    def test_output_preferences(self):
        settings=QSettings(str(self.root/"prefs.ini"),QSettings.IniFormat)
        w=Editor(settings)
        self.addCleanup(w.deleteLater)
        w.video_mode.setCurrentIndex(w.video_mode.findData("ltx"))
        w.stabilize.setChecked(True)
        w.output_rate.setCurrentIndex(w.output_rate.findData(48))
        with patch.object(w,"start_instruction") as start:
            w.sample_idle()
            req=start.call_args.args[0]
            self.assertEqual(req.fps,48)
            self.assertTrue(req.stabilize)
            w.chat_command("待機 30fps")
            self.assertEqual(start.call_args.args[0].fps,30)
            w.output_rate.setCurrentIndex(w.output_rate.findData(0))
            w.video_mode.setCurrentIndex(w.video_mode.findData("vace"))
            w.retry_video()
            self.assertEqual(start.call_args.args[0].fps,16)
        other=Editor(settings)
        self.addCleanup(other.deleteLater)
        self.assertEqual(other.output_rate.currentData(),0)
        self.assertTrue(other.stabilize.isChecked())

    def test_optional_lighting(self):
        from moviemaker.lighting import stabilize
        from PIL import Image
        for i, level in enumerate((95,120,145)):
            Image.new("RGB",(64,96),(level,)*3).save(self.root/f"{i:04d}.png")
        stabilize(self.root,3,lambda *_:None)
        with Image.open(self.root/"0000.png") as frame:
            self.assertGreater(frame.getpixel((0,0))[0],110)
