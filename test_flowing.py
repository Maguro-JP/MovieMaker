"""絵の中の水と雲を流す処理と、同じ絵を続ける場面で時間が逆に進まないことの試験。

絵を動かす計算は torch が要るので、無い所では飛ばす（同梱の AI 用の Python では動く）。
"""
from dataclasses import replace
import os
from pathlib import Path
import re
import sys
import tempfile
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from moviemaker import ai_movie, flowing, generate_ai, parallax
from moviemaker.pipeline import ffmpeg_run
from moviemaker.pngcodec import write_png

try:
    from moviemaker import long_movie
    from moviemaker.instruction import Request
except ImportError:  # AI 用の Python には、画面の部品が無い
    long_movie = None
try:
    import numpy
    from PIL import Image
    import torch
    READY = hasattr(torch, "from_numpy")
except ImportError:
    READY = False


class AskedTest(unittest.TestCase):
    """指示に水や空があるときだけ、その種類を選ぶ。"""

    def test_scenes_with_water_or_sky(self):
        for text, wanted in (("海岸に波が打ち寄せる、実写風", ("sea",)), ("森の中を川が流れる", ("river", "plants")), ("草原の丘の上を雲が流れる", ("clouds", "plants")),
                             ("少女が滝の前に立つ", ("waterfall", "lake")), ("少年が砂浜を走る", ("sea",)), ("湖にボートが浮かぶ", ("lake",)),
                             ("夕焼けの川辺", ("river", "clouds")), ("青空の下を歩く少女", ("clouds",)), ("海を眺める少年", ("sea",)),
                             ("小川のほとりの鹿", ("river",)), ("A boy runs on the beach at sunset", ("sea", "clouds"))):
            with self.subTest(text):
                self.assertEqual(generate_ai.flowing_asked(text), wanted)

    def test_names_and_other_meanings_are_left_alone(self):
        for text in ("川崎の街を歩く", "石川さんが歩く", "北海道の雪原", "上海の街", "熱海の温泉", "海外旅行", "海賊が剣を構える", "池袋の駅前", "空港で待つ女性",
                     "空の箱を持つ男", "滝沢さんが笑う", "電波塔", "海の絵を描いた壁の前に立つ女性", "波の模様の着物を着た女性", "「海」という看板の店", "A man rides a seat"):
            with self.subTest(text):
                self.assertEqual(generate_ai.flowing_asked(text), ())

    def test_a_likeness_elsewhere_in_the_words_does_not_stop_the_water(self):
        """たとえ、氷、写真の語が文にあっても、その水のことでなければ流す。"""
        for text, wanted in (("映画のワンシーンのような海辺を歩く少女", ("sea",)), ("鏡のような湖に映る山", ("lake",)), ("宝石のように輝く海", ("sea",)),
                             ("アニメのような青空の下を歩く少女", ("clouds",)), ("滝の前で写真を撮る人", ("waterfall", "lake")), ("海の写真を撮る少年", ("sea",)),
                             ("海辺のカフェでかき氷を食べる女性", ("sea",)), ("氷の入ったグラスと青い海", ("sea",)), ("水族館の前の海", ("sea",)),
                             ("静止した人の前を川が流れる", ("river",)), ("凍える寒さの海", ("sea",)), ("宇宙飛行士が砂浜を歩く", ("sea",)), ("海のように広い湖", ("lake",)),
                             ("oil painting of the sea", ("sea",)), ("a photo of a lake, looks like a dream", ("lake",)), ("a girl eating ice cream at the beach", ("sea",))):
            with self.subTest(text):
                self.assertEqual(generate_ai.flowing_asked(text), wanted)

    def test_names_of_seas_rivers_and_skies(self):
        for text, wanted in (("大空を飛ぶ鷲", ("clouds",)), ("冬空の下", ("clouds",)), ("秋空の下の並木道", ("clouds", "plants")), ("上海中心部の青空", ("clouds",)),
                             ("日本海の荒波", ("sea",)), ("瀬戸内海を進む船", ("sea",)), ("太平洋に沈む夕日", ("sea", "clouds")), ("海水浴をする家族", ("sea",)), ("東京湾の夜景", ("sea",)),
                             ("鴨川を眺める二人", ("river",)), ("隅田川の花火大会", ("river",)), ("ナイル川を下る船", ("river",)), ("紅葉の渓谷", ("river", "plants")),
                             ("滝壺で泳ぐ少年", ("waterfall", "lake")), ("waves crash on the rocks", ("sea",)), ("a boat in the bay", ("sea",)), ("children in a pool", ("lake",))):
            with self.subTest(text):
                self.assertEqual(generate_ai.flowing_asked(text), wanted)

    def test_words_that_only_look_like_water_or_sky(self):
        for text in ("人波が押し寄せる駅前", "電波が届かない山小屋", "海の幸の丼ぶり", "砂の海を歩くラクダ", "川の字で寝る親子", "広い空間にある椅子", "空中ブランコに乗る男", "空想にふける少女",
                     "空いた席に座る", "出雲大社の鳥居", "海のない街", "池のない広場", "海のような青い目の少女", "滝のような汗をかく男", "波の柄の浴衣を着た女性", "空のグラス", "湾岸道路を走る車",
                     "台湾の夜市", "a sea of flowers", "a live stream of a gamer", "a stream of people", "eyes like the ocean", "a poster of the sea on the wall", "She waves her hand", "a pool table"):
            with self.subTest(text):
                self.assertEqual(generate_ai.flowing_asked(text), ())

    def test_scenes_with_trees_or_grass(self):
        for text in ("森の中を少女が歩く", "静かな森", "竹林を歩く侍", "草原を走る馬", "桜並木の下を歩く二人", "ひまわり畑の少女", "公園のベンチに座る老人", "木漏れ日の道",
                     "大きな木の下で本を読む", "ジャングルを進む探検家", "田んぼの道を自転車で走る", "満開の桜", "ススキが風に揺れる", "林の中の小屋", "A fox in the forest",
                     "a girl under the trees", "children in a park", "wind blowing through the grass"):
            with self.subTest(text):
                self.assertEqual(generate_ai.flowing_asked(text), ("plants",))

    def test_words_that_only_look_like_trees_or_grass(self):
        for text in ("森さんが笑う", "森田さんが歩く", "青森の街", "森永の箱", "小林さんが歩く", "松林さんが歩く", "林檎を食べる", "木の机", "木製の椅子", "森の絵を見る少女",
                     "無風の草原", "風のない森", "凍った森", "桜田門の前", "桜の柄の着物", "花柄の服", "草食の恐竜", "海底の森", "She leaves the room", "a wooden table",
                     "a Christmas tree in the room", "a family tree", "He parks the car", "a parking lot", "a poster of a forest", "a windless meadow"):
            with self.subTest(text):
                self.assertEqual(generate_ai.flowing_asked(text), ())

    def test_what_does_not_flow(self):
        for text in ("凍った湖", "海中を泳ぐ魚", "水槽の金魚と青い海の写真", "天の川を見上げる", "満天の星空と雲", "A frozen lake", "湖が凍る朝", "氷の張った池の上を滑る少女", "時間が止まった街と青い海", "海の中を泳ぐ人魚"):
            with self.subTest(text):
                self.assertEqual(generate_ai.flowing_asked(text), ())


@unittest.skipUnless(READY, "PyTorch が無い環境です。")
class FlowTest(unittest.TestCase):
    SIZE = (320, 180)

    def setUp(self):
        random = numpy.random.default_rng(1)
        rough = Image.fromarray(random.integers(0, 90, (36, 64), numpy.uint8)).resize(self.SIZE, Image.BICUBIC)
        picture = numpy.stack([numpy.asarray(rough)] * 3, -1).astype(int)
        picture[:90, :, 0] += 150  # 上の半分は赤い岸、下の半分は青い水
        picture[90:, :, 2] += 150
        picture[100:150, 140:180] = (20, 240, 20)  # 水に立つ、緑の人
        self.picture = Image.fromarray(picture.astype(numpy.uint8))
        self.points = numpy.zeros((150, 512, 512), numpy.float32)
        self.points[13] = 1
        self.points[flowing.SEA, 256:] = 12
        self.points[12, 284:427, 224:288] = 24

    def found(self, kinds=("sea",)):
        return flowing.areas(self.points, kinds, self.SIZE, self.picture)

    def frame(self, flow, time):
        source = torch.from_numpy(numpy.asarray(self.picture).copy()).permute(2, 0, 1)[None].float()
        width, height = self.SIZE
        ys, xs = torch.meshgrid((torch.arange(height) + .5) * 2 / height - 1, (torch.arange(width) + .5) * 2 / width - 1, indexing="ij")
        return flow.paint(source, torch.stack((xs, ys))[None], source, time)[0].permute(1, 2, 0).numpy()

    def test_only_the_water_is_chosen_and_the_person_is_not(self):
        sea = self.found()["sea"]
        self.assertEqual(float(sea[:90].max()), 0)
        self.assertEqual(float(sea[100:150, 140:180].max()), 0)
        self.assertGreater(float((sea[95:] > .5).float().mean()), .5)

    def test_what_is_not_in_the_picture_is_left_out(self):
        self.assertEqual(self.found(("clouds",)), {})
        self.points[:] = 0
        self.points[13] = 9
        self.assertEqual(self.found(), {})

    def test_words_help_to_find_water_the_model_is_not_sure_of(self):
        self.points[flowing.SEA] = 0
        self.points[4, 256:], self.points[flowing.SEA, 256:] = 6, 4.5  # 波を、木と取り違えた絵
        self.assertIn("sea", self.found())

    def test_the_water_moves_and_everything_else_stays(self):
        still = numpy.asarray(self.picture).astype(float)
        for kind in ("sea", "lake", "river"):
            with self.subTest(kind):
                flow = flowing.Flowing(self.found((kind,)), 16 / 9, 3)
                frames = [self.frame(flow, time) for time in (.4, 1., 7.3)]
                for frame in frames:
                    self.assertEqual(abs(frame[:90] - still[:90]).max(), 0, "岸が動きました。")
                    self.assertEqual(abs(frame[100:150, 140:180] - still[100:150, 140:180]).max(), 0, "人が動きました。")
                self.assertGreater(abs(frames[0] - frames[1])[150:].mean(), 1, "水が動いていません。")

    def test_nothing_but_water_flows_into_the_water(self):
        """縁のそばに、岸の赤や、人の緑が流れて来ると、残像に見える。"""
        self.points[flowing.WATERFALL, 256:] = self.points[flowing.SEA, 256:]
        self.points[flowing.SEA] = 0
        flow = flowing.Flowing(self.found(("waterfall",)), 16 / 9, 3)
        water = numpy.ones(self.SIZE[::-1], bool)
        water[:90] = water[100:150, 140:180] = False
        for time in (0, .3, .55, .8):
            frame = self.frame(flow, time)[water]
            self.assertLess(frame[:, 0].max(), 130, "岸が流れて来ました。")
            self.assertLess((frame[:, 1] - frame[:, 0]).max(), 60, "人が流れて来ました。")

    def test_water_goes_down_and_never_jumps(self):
        flow = flowing.Flowing(self.found(("river",)), 16 / 9, 3)
        before, after = (flow.fields(time)[0][1] for time in (1., 1.01))
        inside = flow.found["river"] > .9
        self.assertGreater(float(((before - after)[inside] > 0).float().mean()), .9, "取る所が上へ動けば、絵は下へ流れます。")
        for start in range(12):
            one, two = (self.frame(flow, start / 6 + step / 24) for step in (0, 1))
            self.assertLess(abs(one - two).max(), 90)

    def test_a_place_is_never_two_kinds_of_water(self):
        """滝と滝つぼは、流れの周期が違う。両方に入った所では、始めへ戻るときに水が飛ぶ。"""
        self.points[flowing.WATERFALL, 128:384] = 11
        found = self.found(("waterfall", "lake", "clouds"))
        self.assertEqual(set(found), {"waterfall", "lake"})
        self.assertFalse(((found["waterfall"] > 0) & (found["lake"] > 0)).any())

    def test_leaves_sway_where_they_are_and_the_trunk_does_not(self):
        picture = numpy.asarray(self.picture).copy()
        picture[:90] = numpy.asarray(self.picture)[:90, :, 1:2] * [.5, 2, .3] + [0, 40, 0]  # 緑の葉
        picture[:90, 200:240] = numpy.asarray(self.picture)[:90, 200:240, 1:2] * [.5, .4, .3] + [60, 40, 20]  # 茶色の幹
        self.picture = Image.fromarray(picture.astype(numpy.uint8))
        self.points[4, :256] = 12
        found = self.found(("plants",))
        self.assertEqual(set(found), {"plants"})
        flow, still = flowing.Flowing(found, 16 / 9, 3), picture.astype(float)
        frames = [self.frame(flow, step / 12) for step in range(48)]
        for frame in frames:
            self.assertEqual(abs(frame[90:] - still[90:]).max(), 0, "水と人が動きました。")
            self.assertLess(abs(frame[:80, 212:228] - still[:80, 212:228]).max(), 2, "幹が動きました。")
        self.assertGreater(abs(frames[6] - frames[18])[10:70, 20:180].mean(), .5, "葉が動いていません。")
        picture[:90, 60:72] = picture[:90, 60:72] // 3  # 葉の影で、緑に見える細い幹
        self.picture = Image.fromarray(picture.astype(numpy.uint8))
        thin = self.found(("plants",))["plants"]
        with patch.object(flowing, "_trunks", lambda picture, mask: 0.):
            colours = self.found(("plants",))["plants"]
        self.assertLess(float(thin[20:60, 60:72].mean()), float(colours[20:60, 60:72].mean()) / 3, "細い幹が揺れます。")
        self.assertGreater(float(thin[20:60, 100:180].mean()), .7)
        self.assertLess(max(abs(one - two).max() for one, two in zip(frames, frames[1:])), 60, "葉が飛びました。")
        inside = found["plants"] > 0
        self.assertLess(max(float(flow.fields(time)[0][:, inside].abs().max()) for time in range(0, 600, 7)), .05, "時間がたつと、葉が流れて行きます。")

    def test_a_reflection_in_the_water_is_not_grass(self):
        """水に映った脚や木は、草と見分けられることがある。水の語が指示に無くても、水と競わせる。"""
        self.points[flowing.WATER, 256:], self.points[9, 256:] = 10, 12
        self.points[flowing.SEA] = 0
        self.points[4, :256] = 12
        self.picture = Image.new("RGB", self.SIZE, (60, 160, 40))
        plants = self.found(("plants",))["plants"]
        self.assertGreater(float(plants[20:60].min()), .5)
        self.points[9, 256:] = 9
        self.assertEqual(float(self.found(("plants",))["plants"][100:].max()), 0)

    def sky(self):
        self.points[:] = 0
        self.points[flowing.SKY, :256] = self.points[13, 256:] = 9

    def test_clouds_start_from_the_picture_and_drift_without_a_jump(self):
        self.sky()
        flow = flowing.Flowing(self.found(("clouds",)), 16 / 9, 3)
        still = numpy.asarray(self.picture).astype(float)
        self.assertLess(abs(self.frame(flow, 0) - still).max(), 1)
        self.assertGreater(abs(self.frame(flow, 4)[20:60] - still[20:60]).mean(), 1)
        period = flowing.KINDS["clouds"][1]
        self.assertLess(abs(self.frame(flow, period - .01) - self.frame(flow, period + .01)).max(), 3, "くり返しの切れ目が見えます。")

    def test_a_thin_tree_in_front_of_the_sky_is_not_sky(self):
        self.sky()
        depth = numpy.zeros(self.SIZE[::-1], numpy.float32)
        depth[90:], depth[:90, 100:106] = .6, .5
        sky = flowing.areas(self.points, ("clouds",), self.SIZE, self.picture, depth)["clouds"]
        self.assertEqual(float(sky[:, 100:106].max()), 0)
        self.assertGreater(float(sky[20:60, 200:].min()), .9)

    def test_the_same_seed_moves_the_same_way(self):
        one, two = (self.frame(flowing.Flowing(self.found(), 16 / 9, 3), 2.) for _ in range(2))
        self.assertEqual(abs(one - two).max(), 0)

    def test_the_worker_flows_and_goes_on_when_it_cannot(self):
        for broken in ("", "see", "paint"):
            notes = []
            with self.subTest(broken), tempfile.TemporaryDirectory() as tmp:
                source = Path(tmp) / "source.png"
                self.picture.save(source)
                config = dict(picture=str(source), size=list(self.SIZE), path=[(0, 0, 0, .7)] * 4, folder=tmp, flowing=("sea",), seed=1, fps=4)
                see = patch.object(flowing, "see", side_effect=ValueError("壊れ") if broken == "see" else None, return_value=self.points)
                paint = patch.object(flowing.Flowing, "paint", side_effect=ValueError("壊れ")) if broken == "paint" else patch.dict({})
                with patch.object(parallax, "measure", side_effect=ValueError("無し")), patch.object(parallax, "model_path", return_value=""), \
                        see, paint, patch.dict(sys.modules, {"flowing": flowing}):
                    parallax.draw(config, lambda *note: notes.append(note))
                frames = [numpy.asarray(Image.open(Path(tmp) / f"{i:04d}.png")).astype(int) for i in range(4)]
                self.assertEqual(abs(frames[0] - frames[3])[150:].mean() > 1, not broken)
                self.assertEqual((Path(tmp) / parallax.ALIVE).exists(), broken != "see")
                self.assertEqual(any("水や雲" in note[1] for note in notes if note[0] == "logged"), bool(broken))


@unittest.skipIf(long_movie is None, "画面の部品が無い環境です。")
class GoingOnTest(unittest.TestCase):
    """同じ絵を続ける場面では、カメラだけが戻り、雪や川は先へ進む。"""

    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        for name in ("system_temp", "ready_work_folder"):
            self.enterContext(patch.object(long_movie, name, return_value=str(self.root)))
        self.drawn, self.moved, self.alive, self.broken_at = [], [], True, 0

        def draw(folder, check, stage, config):
            self.drawn.append(config["prompt"])
            width, height = config["size"]
            write_png(str(Path(folder) / "0000.png"), width, height, bytes([len(self.drawn) * 40]) * (width * height * 3))

        def move(folder, check, stage, config):
            self.moved.append(config)
            if len(self.moved) == self.broken_at:
                raise RuntimeError("動かせません")
            level = Path(config["picture"]).read_bytes()
            for number in range(len(config["path"])):
                (Path(folder) / f"{number:04d}.png").write_bytes(level)
            if self.alive:
                (Path(folder) / parallax.ALIVE).touch()
        self.enterContext(patch.object(ai_movie, "draw_picture", draw))
        self.enterContext(patch.object(ai_movie, "run_on_cpu", move))
        self.request = Request("雪が降る森を鹿が歩く", None, 18, 16, str(self.root / "out.mp4"), engine="turbo")

    def make(self, req=None):
        req = req or self.request
        long_movie.make(req, req.destination, lambda: None, lambda *_: None)
        done = ffmpeg_run(["-nostdin", "-i", req.destination, "-map", "0:v", "-f", "null", "-"], capture_output=True, timeout=60)
        self.assertEqual(int(re.findall(rb"frame=\s*(\d+)", done.stderr)[-1]), req.seconds * req.fps)

    def test_time_goes_on_while_the_camera_comes_back(self):
        self.make()
        self.assertEqual(len(self.drawn), 1, "絵は 1 枚だけ描きます。")
        lengths = [seconds for _, seconds in long_movie.parts_of(self.request)]
        self.assertGreater(len(lengths), 1)
        self.assertEqual([len(config["path"]) for config in self.moved], [seconds * self.request.fps for seconds in lengths])
        self.assertEqual([config["since"] for config in self.moved], [sum(lengths[:at]) for at in range(len(lengths))])
        self.assertEqual(len({config["seed"] for config in self.moved}), 1)
        for before, after in zip(self.moved, self.moved[1:]):
            self.assertEqual(after["path"], before["path"][::-1][:len(after["path"])])
            self.assertEqual(after["whole"], self.moved[0]["path"], "大きさが、場面の切れ目で変わらないようにします。")

    def test_a_picture_without_moving_things_is_only_turned(self):
        self.alive = False
        self.make()
        self.assertEqual((len(self.drawn), len(self.moved)), (1, 1))

    def test_a_scene_that_cannot_go_on_is_turned(self):
        self.broken_at = 2
        self.make()
        self.assertEqual((len(self.drawn), len(self.moved)), (1, 2), "そのあとは、できた動画を折り返すだけで、止まりません。")

    def test_what_a_failed_run_left_is_not_used(self):
        """途中で止まった回の控えを使うと、作り直した場面の次から、別の絵になる。"""
        with patch.object(ai_movie, "run_process", side_effect=RuntimeError("動画にできません")), self.assertRaises(RuntimeError):
            self.make()
        self.assertEqual(len(list(self.root.glob("*/moving/01.json"))), 1)
        self.alive = False
        self.make()
        self.assertEqual((len(self.drawn), [config["since"] for config in self.moved]), (2, [0, 0]))

    def test_frames_are_kept_when_the_note_cannot_be_written(self):
        """控えは、次の場面のための物。書けなくても、できたコマで動画を仕上げる。"""
        with patch.object(ai_movie.shutil, "copyfile", side_effect=PermissionError("使用中です")):
            self.make()
        self.assertEqual((len(self.drawn), len(self.moved)), (1, 1))
        self.assertEqual(self.moved[0]["engine"], "parallax")

    def test_scenes_that_go_on_are_counted_in_the_time(self):
        """雪や川のある場面は、折り返すだけの場面と違い、コマを全部作る。"""
        self.assertGreater(min(long_movie.work(self.request)[1:]), .1)
        self.assertEqual(max(long_movie.work(replace(self.request, prompt="雪の積もった町を鹿が歩く"))[1:]), .1)

    def test_the_next_event_is_drawn_anew(self):
        self.make(replace(self.request, prompt="雪が降る森を鹿が歩く。雪の中を狐が走る", seconds=20))
        self.assertEqual([config["since"] > 0 for config in self.moved], [False, True, False, True])
        self.assertEqual(len(self.drawn), 2)


class BundleTest(unittest.TestCase):
    """配布する物に、場面を見分けるモデルと、その許諾の表示が入ること。"""

    def test_every_build_puts_the_model_in_before_making_the_exe(self):
        root = Path(__file__).parent
        spec = (root / "MovieMaker.spec").read_text(encoding="utf-8")
        for part in ('("moviemaker/flowing.py", "moviemaker")', f"moviemaker/{flowing.NAME}", "licenses/PP-MobileSeg.txt"):
            self.assertIn(part, spec)
        words = (root / "licenses/PP-MobileSeg.txt").read_text(encoding="utf-8")
        self.assertIn("Apache License", words)
        self.assertIn(flowing.REVISION, words)
        for name in ("release-windows.yml", "ai-bundle-check.yml", "full-check.yml"):
            with self.subTest(name):
                text = (root / ".github/workflows" / name).read_text(encoding="utf-8")
                self.assertLess(text.index("tools/build_models.py scene"), text.index("PyInstaller --noconfirm"))
                self.assertIn(flowing.CHECKSUM[:8], text, "モデルを替えたら、引き継ぐ物の名前も替えます。")


if __name__ == "__main__":
    unittest.main()
