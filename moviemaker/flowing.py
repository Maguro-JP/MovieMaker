"""1 枚の絵の中の、海、湖、川、滝、雲を流し、木の葉と草を風で揺らす。AI 用の Python で動く。

絵に描かれた水は止まっているので、カメラだけを動かすと、写真の中を進むように見える。水と雲だけを流せば、絵を描き直さずに、
場面に時間が流れる。絵のどこが水かは、場面を見分ける小さいモデルで調べる。

指示に水、空、草木の語があるときだけ動かす。見分けを間違えた所が動くと、地面や人がゆがむため。
動かした所に、水ではない物（人の頭、岸）が流れて来ないように、流れの元が水でない画素は、元の絵のまま残す。
"""
import math
import re

REPO = "srom5/pp-mobileseg-base-ade20k-onnx"
REVISION = "3d2263fef56e6e9ad46292c76df5bde354ff9261"
FILE = "pp-mobileseg-base.onnx"
CHECKSUM = "7ce5e6dd5ca4496bab5b995dc14b6c5218d48f75c0abbb5c90093473614c033f"
SIZE = 24_139_151
NAME = "pp-mobileseg-base-ade20k.onnx"  # アプリに同梱するときの名前。このファイルの隣に置く

SIDE = 512  # モデルが見る絵の、縦と横
# モデルの 150 種類のうち、ここで使う物の番号
SKY, WATER, SEA, RIVER, POOL, WATERFALL, FOUNTAIN, LAKE = 2, 21, 26, 60, 109, 113, 104, 128
PLANTS = (4, 9, 17, 29, 66, 72)  # 木、草、植物、畑、花、ヤシ
KEPT = (12, 126, 76, 103)  # 人、動物、ボート、船。水に浮かぶ物を、水と取り違えない
HINT = 3.  # 指示にある物を、どれだけ見分けやすくするか。波を林、遠い海を砂浜と取り違える絵がある
CLOSER = .06  # 空より、これだけ近い所は、空ではない（奥行きは、0 が遠く、1 が近い）
SWAY = .018  # 葉と草の揺れの大きさ（絵の高さの半分が 1）
LEAST = .01  # 絵のこれより狭い所しか無ければ、動かさない
FIELD = 320  # 動きの並びの、長い辺

# 1 秒に進む速さ（絵の高さの半分が 1）、くり返しの秒数、波の強さ
KINDS = {"sea": (.022, 2.6, 1.), "lake": (.006, 4., .7), "river": (.07, 1.5, .6), "waterfall": (.5, .8, 0.), "clouds": (.02, 16., 0.), "plants": (0., 1., 0.)}

_ALONE = "(?<![一-鿿々ァ-ヶー])"
_SKY_BEFORE = "大|青|冬|秋|夏|春|寒|朝|夕|曇り?|晴れ|上|梅雨|夕焼け|朝焼け"
_RIVERS = "鴨|隅田|多摩|利根|信濃|最上|長良|四万十|淀|桂|神田|木曽|球磨|北上|阿武隈|筑後|[ァ-ヶー]{2,}"
_JAPANESE_WORDS = (
    ("waterfall", "滝(?![一-鿿]|つぼ)|滝(?:壺|つぼ)"),
    ("river", f"{_ALONE}(?:小|大)?川(?![崎越柳口島村上田]|の字)|(?:{_RIVERS})川(?![一-鿿]|さん|くん|ちゃん)|(?<![一-鿿])(?:渓流|渓谷|清流|運河|せせらぎ)"
              "|川(?:辺|岸|沿い|面|原|の(?:流れ|ほとり|土手|河川敷)|が流れ|を(?:眺|渡|下[るっりれ]|泳))"),
    ("sea", f"{_ALONE}(?<!の)(?:青い?|夜の)?海(?![一-鿿]|の[幸家日]|老|外)|(?<=[^砂人花光雲火本炎緑][の])海(?![一-鿿]|の[幸家日])"
            "|(?:日本|瀬戸内|地中|南シナ|東シナ|カリブ|オホーツク|エーゲ|アドリア|バルト|北極|荒)海|海(?:辺|岸|面|原|上の|沿い|水浴)|大海原|太平洋|大西洋|インド洋|航海"
            "|砂浜|浜辺|波打ち際|ビーチ|(?<![人電音周寒年余脳短長])波(?:が|の|しぶき|打ち)|荒波|大波"
            f"|{_ALONE}港(?![区一-鿿])|(?<!台)湾(?![曲岸一-鿿])"),
    ("lake", f"湖|{_ALONE}池(?![袋田上])|水面|水辺|プール"),
    ("clouds", f"(?<![出八])雲(?![仙母丹])|(?:{_SKY_BEFORE})空(?![港市教文駐])|[いのた]空(?![一-鿿い]|っぽ|き)(?!の(?:箱|瓶|缶|皿|コップ|グラス|部屋))|空(?=一面|高く)"
               f"|{_ALONE}空(?![一-鿿いき]|っぽ|の(?:箱|瓶|缶|皿|コップ|グラス|部屋))|空飛ぶ|夕焼け|朝焼け|夕日|夕陽|朝日"))
_WOODS = "竹|松|杉|雑木|白樺|原生|針葉樹|広葉樹|ブナ|森"
_TREES = "桜|松|柳|杉|竹|梅|楓|もみじ|モミジ|銀杏|イチョウ|ヤシ|椰子|リンゴ|りんご|大きな|一本の"
_PLANTS = (f"{_ALONE}森(?=[のをでにへがとや、。]|$)|(?:{_WOODS})林(?![一-鿿]|さん|くん|ちゃん)|{_ALONE}林(?=の(?:中|奥)|を|に|で|道)|木々|木立|並木|樹木|樹海|大木|巨木|木陰|木漏れ日|木の(?:葉|下|枝)|(?:{_TREES})の?木(?![一-鿿])"
           "|草原|草むら|草地|草花|芝生|牧草|野原|高原|牧場|里山|茂み|竹やぶ|竹藪|ジャングル|密林|(?:花|麦|茶|ひまわり|ヒマワリ|向日葵|菜の花|ラベンダー|トウモロコシ)畑|田んぼ|水田|稲穂|ススキ|すすき"
           "|紅葉|新緑|若葉|青葉|満開の桜|桜(?:並木|が(?:咲|満開|舞|散)|の(?:花|下))|公園|庭園")
_ENGLISH_PLANTS = (r"(?:rain)?forests?|(?:the|deep|dark|snowy) woods|woodlands?|jungles?|meadows?|grasslands?|grass|grassy|prairies?|foliage|orchards?|bamboo|gardens?"
                   r"|(?<!christmas )(?<!family )trees?|(?:autumn|green|maple|fallen|falling|rustling) leaves|(?:flower|wheat|rice|sunflower|lavender|corn) fields?|(?:the|a|city|public) park")
_CALM = re.compile(r"無風|風[がもの](?:全く|まったく)?(?:無い|ない|無く|なく|止|や[んみ])|\b(?:windless|no wind|without (?:any )?wind)\b", re.IGNORECASE)
_ENGLISH_WORDS = (
    ("waterfall", r"waterfalls?"), ("river", r"rivers?|(?<!live )(?<!video )streams?(?! of (?!water))|creeks?|canals?"),
    ("sea", r"seas?(?! of)|oceans?|beach(?:es)?|seaside|seashore|shores?|shoreline|coast|harbou?r|bay(?! windows?)"
            r"|(?:ocean|sea|crashing|rolling|breaking|gentle|huge|big|the) waves|waves (?:crash|roll|break|lap)\w*"),
    ("lake", r"lakes?|ponds?|(?<!car )pools?(?! tables?| balls?| halls?)"), ("clouds", r"clouds?|sky|skies|sunsets?|sunrises?"))
# たとえ（「海のような青い目」）、絵や柄の中の水、無い物、凍った水は、読む前に消す。文の全体では決めない。
# 「鏡のような湖」「海辺でかき氷を食べる」の水は流れる
_PLACES = "(?:森|草原|花畑|竹林|木々|桜|大海原|海|湖|池|川|滝|波|雲|空|砂浜|プール|水面)"
_NOT_THERE = re.compile(
    f"{_PLACES}(?:の?よう[なに]|みたい|のごと[くき])"
    f"|{_PLACES}[^、。]{{0,4}}?(?:柄|(?<!空)模様|が(?:プリント|刺繍|印刷))|{_PLACES}(?:や[^、。]{{1,4}})?(?:の絵|[がを]描|のポスター|の写真(?!を撮)|の切手|の掛け軸|の屏風|のロゴ|のゲーム|のタトゥー|の模型|の壁紙)"
    f"|(?:描かれた|描いた|プリントされた|刺繍された|写った){_PLACES}"
    f"|{_PLACES}[がもの](?:見え)?(?:無い|ない|なくな|なかった)|雲[一ひ]?と?つ(?:も)?(?:無い|ない)[^、。]{{0,2}}空|快晴の空"
    f"|凍(?!え|てつく)[^、。]{{1,6}}?{_PLACES}|(?:流氷の|氷の張った|氷に覆われた|氷の|静止した){_PLACES}|{_PLACES}[がはも][^、。]{{0,6}}?(?:凍(?!え)|氷に)|氷海|氷瀑")
_ENGLISH_PLACES = r"(?:waterfalls?|rivers?|streams?|seas?|oceans?|beach(?:es)?|lakes?|ponds?|waves?|clouds?|sky|forests?|jungles?|meadows?|trees?)"
_NOT_THERE_ENGLISH = re.compile(
    rf"\b(?:like|no|without)(?: an?| the| any)? (?:\w+ )?{_ENGLISH_PLACES}\b|\b{_ENGLISH_PLACES}[- ](?:patterns?|patterned|prints?|posters?|themed|wallpaper|logo|tattoo)\b"
    rf"|\b(?:posters?|murals?|tattoos?|postcards?|stickers?|patterns?) of (?:an? |the )?(?:\w+ )?{_ENGLISH_PLACES}\b"
    rf"|\b(?:frozen|icy)(?: \w+)? {_ENGLISH_PLACES}\b|\b{_ENGLISH_PLACES} (?:is |are |was )?(?:frozen|covered (?:in|with) ice)\b", re.IGNORECASE)
# 水の中では、絵の全体が水と見分けられて、画面ごと揺れる。時間の止まった場面は、止めておく。星の並びは流れない
_STILL = re.compile("水中|海中(?!心)|海底|湖底|[海湖]の(?:中(?![央心])|底)|水槽|水族館(?!の[前外]|[へに]向)|宇宙(?![船人服飛])|時(?:間)?[がは、]?止ま"
                    r"|\b(?:underwater|undersea|aquarium|outer space|time (?:stops|has stopped|stands still))\b", re.IGNORECASE)
_STARS = re.compile(r"星空|夜空|満天|天の川|オーロラ|\b(?:starry|stars|night sky|milky way|aurora)\b", re.IGNORECASE)


def asked(text, japanese):
    """指示にある、絵の中で動く物（KINDS の名前）。水は、いちばん目立つ 1 種類と、滝。"""
    if _STILL.search(text):
        return ()
    stars = _STARS.search(text)
    text = (_NOT_THERE if japanese else _NOT_THERE_ENGLISH).sub("、" if japanese else ", ", text.replace("天の川", "星空"))
    words = [(kind, pattern) if japanese else (kind, rf"\b(?:{pattern})\b") for kind, pattern in (_JAPANESE_WORDS if japanese else _ENGLISH_WORDS)]
    found = [kind for kind, pattern in words if re.search(pattern, text, 0 if japanese else re.IGNORECASE)]
    water = [kind for kind in found if kind in ("river", "sea", "lake")][:1]
    if "waterfall" in found and not water:
        water = ["lake"]  # 滝つぼ。滝と同じ速さでは落とさない
    clouds = ["clouds"] if "clouds" in found and not stars else []
    plants = [] if _CALM.search(text) or not re.search(_PLANTS if japanese else rf"\b(?:{_ENGLISH_PLANTS})\b", text, 0 if japanese else re.IGNORECASE) else ["plants"]
    return tuple(["waterfall"] * ("waterfall" in found) + water + clouds + plants)


def see(picture, model, threads=2):
    """絵の場面を見分けた点数（150 種類×縦×横）。"""
    import numpy as np
    import onnxruntime
    from PIL import Image
    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads = threads
    session = onnxruntime.InferenceSession(model, sess_options=options, providers=["CPUExecutionProvider"])
    pixels = np.asarray(picture.convert("RGB").resize((SIDE, SIDE), Image.Resampling.BICUBIC), np.float32) / 255
    pixels = (pixels - np.array([.485, .456, .406], np.float32)) / np.array([.229, .224, .225], np.float32)
    points = session.run(None, {session.get_inputs()[0].name: pixels.transpose(2, 0, 1)[None]})[0][0]
    if not np.isfinite(points).all():
        raise ValueError("場面を見分けた値が壊れています。")
    return points


def areas(points, kinds, grid, picture=None, depth=None):
    """kinds ごとの、流してよい所（縦×横。0〜1）。縁は 0 へなだらかに下げる。狭すぎる物は入れない。"""
    import numpy as np
    import torch
    from torch.nn import functional
    falls = [WATERFALL, FOUNTAIN]
    waters = [WATER, SEA, RIVER, POOL, LAKE] + ([] if "waterfall" in kinds else falls)
    members = {kind: [SKY] if kind == "clouds" else list(PLANTS) if kind == "plants" else falls if kind == "waterfall" else waters for kind in kinds}
    points = np.array(points)
    # 空は、手掛かりが無くても見分けられる。水は、どの種類も同じだけ見分けやすくして、1 つの画素を 2 つの種類に入れない。
    # 滝と川では流れの周期が違い、両方に入ると、始めへ戻る所が見える
    hinted = [list(KEPT), *(names for kind, names in members.items() if kind != "clouds")]
    if "plants" in members and waters not in hinted:
        hinted.append(waters)  # 水に映った物を、草と取り違えない
    for names in hinted:
        points[names] += HINT
    found = {}
    for kind, names in members.items():
        others = np.array(points)
        others[names] = -np.inf
        lead = points[names].max(0) - others.max(0)
        mask = torch.from_numpy(1 / (1 + np.exp(-2 * np.clip(lead, -20, 20))).astype(np.float32))[None, None]
        mask = functional.interpolate(mask, size=grid[::-1], mode="bilinear", align_corners=False, antialias=True)
        mask = (mask > .5).float()
        if kind == "clouds" and depth is not None:  # 細い幹や電柱は、空と見分けられる。空より近ければ、動かさない
            far = functional.interpolate(torch.from_numpy(np.array(depth, np.float32))[None, None], size=grid[::-1], mode="area")
            if mask.sum():
                mask = mask * (far < far[mask > 0].median() + CLOSER)
        mask = -functional.max_pool2d(-functional.pad(mask, (3,) * 4, mode="replicate"), 7, 1)
        mask = functional.avg_pool2d(functional.pad(mask, (5,) * 4, mode="replicate"), 11, 1)
        mask = (mask * 2 - 1).clamp(0, 1)
        if kind == "waterfall" and picture is not None:  # しぶきの後ろの岩は、滝と見分けられても動かさない
            mask = mask * _white(picture, mask)
        if kind == "plants" and picture is not None:
            mask = mask * _leaves(picture, mask) * (1 - _trunks(picture, mask))
        mask = mask[0, 0]
        if float((mask > .5).float().mean()) >= LEAST:
            found[kind] = mask
    return found


def _white(picture, mask):
    """滝の中で、水の白さに近い所ほど 1 に近い並び。"""
    import numpy as np
    import torch
    from PIL import Image
    from torch.nn import functional
    light = picture.convert("L").resize(mask.shape[:1:-1], Image.Resampling.BOX)
    light = torch.from_numpy(np.asarray(light, np.float32).copy())
    inside = light[mask[0, 0] > .5]
    if inside.numel() < 16:
        return 1.
    low, high = torch.quantile(inside, torch.tensor([.25, .9]))
    white = ((light - low) / (high - low).clamp(min=8.) * 2.5).clamp(0, 1)
    return functional.avg_pool2d(functional.pad(white[None, None], (2,) * 4, mode="replicate"), 5, 1)


def _leaves(picture, mask):
    """木の中で、葉や花の色をした所ほど 1 に近い並び。幹が揺れると、木がゴムのように見える。"""
    import numpy as np
    import torch
    from PIL import Image
    from torch.nn import functional
    red, green, blue = torch.from_numpy(np.asarray(picture.convert("RGB").resize(mask.shape[:1:-1], Image.Resampling.BOX), np.float32).copy()).permute(2, 0, 1) / 255
    bright = torch.maximum(torch.maximum(red, green), blue).clamp(min=.05)
    leaf = torch.maximum(torch.maximum((green - red) / bright * 6 + .6, (blue - green) / bright * 6 - .2), (bright - .5) * 4).clamp(0, 1) * ((bright - .08) * 10).clamp(0, 1)
    return functional.avg_pool2d(functional.pad(leaf[None, None], (4,) * 4, mode="replicate"), 9, 1)


def _trunks(picture, mask):
    """縦に長くまっすぐな物（木の幹、柱）ほど 1 に近い並び。光の加減で葉と同じ色になった幹も、揺らさない。"""
    import numpy as np
    import torch
    from PIL import Image
    from torch.nn import functional

    def tall(values, width):  # 縦に長い窓の平均
        return functional.avg_pool2d(functional.pad(values, (width // 2, width // 2, 14, 14), mode="reflect"), (29, width), 1)
    light = torch.from_numpy(np.asarray(picture.convert("L").resize(mask.shape[:1:-1], Image.Resampling.BOX), np.float32).copy())[None, None]
    light = torch.log(light + 20)
    edge = functional.pad(light[..., 2:] - light[..., :-2], (1, 1))
    # 左右の明るさの差を、向きを付けたまま縦に足す。葉では打ち消し合い、縦の縁では残る
    line = functional.max_pool2d(tall(edge, 1).abs(), (1, 9), 1, (0, 4))
    found = ((line / (tall(edge.abs(), 9) + .02) - 1.1) / .7).clamp(0, 1)
    return functional.avg_pool2d(functional.pad(found, (2,) * 4, mode="replicate"), 5, 1)


class Flowing:
    """found の所を流す。seed が同じなら、いつも同じ動きになる。"""

    def __init__(self, found, aspect, seed=0, depth=None):
        import numpy as np
        import torch
        from torch.nn import functional
        random = np.random.default_rng(seed)
        self.found, self.aspect = found, aspect
        rows, columns = next(iter(found.values())).shape
        self.y, self.x = torch.meshgrid(torch.linspace(-1, 1, rows), torch.linspace(-1, 1, columns), indexing="ij")
        # くり返しの始まりを場所ごとにずらす。そろっていると、水の全体が同時にぼやけたり、はっきりしたりする
        rough = torch.from_numpy(random.uniform(-.5, .5, (1, 1, max(3, round(6 * rows / columns) + 1), 7)).astype(np.float32))
        self.offset = functional.interpolate(rough, size=(rows, columns), mode="bicubic", align_corners=True)[0, 0]
        self.near = {}
        for kind, mask in found.items():
            inside = torch.nonzero((mask > .4).any(1))[:, 0]
            top = float(self.y[inside[0], 0]) if len(inside) else -1.
            near = ((self.y - top) / max(.05, 1 - top)).clamp(0, 1)  # 水面の、遠い端が 0、手前が 1
            if depth is not None:
                measured = torch.from_numpy(np.array(depth, np.float32))[None, None]
                near = (near + functional.interpolate(measured, size=(rows, columns), mode="area")[0, 0]) / 2
            self.near[kind] = near + .12
        self.waves = [(random.uniform(-.5, .5), random.uniform(0, 2 * math.pi), random.uniform(.85, 1.15)) for _ in range(5)]
        self.wind = 1 if random.random() < .5 else -1
        self.moving = torch.stack(list(found.values())).amax(0)

    def _ripple(self, near, time):
        """波による、横と縦のずれ。波は手前へ進む。"""
        import torch
        away = 1 / near
        across = self.x * self.aspect * away
        dx, dy = torch.zeros_like(near), torch.zeros_like(near)
        for (slant, phase, pace), fine, strength in zip(self.waves, (5.2, 8.5, 13., 21., 34.), (1., .8, .6, .4, .25)):
            turn = fine * (away * math.cos(slant) + across * math.sin(slant)) + phase + 2.1 * math.sqrt(fine / 5.2) * pace * time
            dy += strength * torch.sin(turn)
            dx += strength * .5 * torch.cos(turn) * math.copysign(1, slant)
        return dx * near * .006, dy * near * .0085

    def _sway(self, near, time):
        """風による、葉や草の横と縦のずれ。風の強い所が、絵を横切っていく。"""
        import torch
        gust = .55 + .45 * torch.sin(2.2 * self.x * self.aspect * self.wind - 1.3 * time + self.waves[0][1])
        dx, dy = torch.zeros_like(near), torch.zeros_like(near)
        for (slant, phase, pace), fine, strength in zip(self.waves, (4., 9., 17., 31.), (1., .7, .5, .35)):
            turn = fine * (self.x * self.aspect * math.cos(slant) + self.y * math.sin(slant)) * self.wind - 1.1 * math.sqrt(fine) * pace * time + phase
            dx += strength * torch.sin(turn)
            dy += strength * .35 * torch.cos(turn * 1.1)
        size = gust * (.5 + near) * SWAY
        return dx * size, dy * size

    def fields(self, time):
        """time 秒の、2 枚の絵の取り方と、2 枚目の濃さ。取り方は、絵の中の位置（-1〜1）からのずれ（横、縦）。

        流れは、少しずつずらした絵を、ずれが大きくなる前に始めの絵へ戻して続ける。戻る所が見えないように、半分ずれた 2 枚を重ねる。"""
        import torch
        first, second = torch.zeros(2, *self.y.shape), torch.zeros(2, *self.y.shape)
        weight = torch.zeros_like(self.y)
        for kind, mask in self.found.items():
            speed, period, ripple = KINDS[kind]
            phase = (time / period + self.offset) % 1
            other = (phase + .5) % 1
            here = mask > 0
            weight = torch.where(here, (2 * phase - 1).abs(), weight)
            flow = speed * period * mask
            if kind in ("sea", "lake", "river"):
                flow = flow * self.near[kind]
            if kind == "plants":
                dx, dy = self._sway(self.near[kind], time)
                for field in (first, second):
                    field[0] += dx * mask
                    field[1] += dy * mask
                continue
            if kind == "clouds":
                # 雲の形は目で追えるので、2 枚が重なる間を短くする。始めは、描いた絵のまま
                phase = time / period % 1
                weight = torch.where(here, max(0., phase - .8) * 5, weight)
                first[0] -= self.wind * flow * phase
                second[0] -= self.wind * flow * (phase - 1)
                continue
            first[1] -= flow * (phase - .5)
            second[1] -= flow * (other - .5)
            if ripple:
                dx, dy = self._ripple(self.near[kind], time)
                for field in (first, second):
                    field[0] += dx * mask * ripple
                    field[1] += dy * mask * ripple
        for field in (first, second):
            field[0] /= self.aspect
        return first, second, weight

    def paint(self, source, place, still, time):
        """カメラを動かしたあとの絵 still に、流れる所だけを描き直して返す。place は、still の画素ごとの、絵の中の位置（1×2×縦×横）。"""
        import torch
        from torch.nn import functional

        def look(field, at):
            return functional.grid_sample(field, at, mode="bilinear", padding_mode="border", align_corners=True)
        size = place.shape[-2:]
        # 動きはなだらかなので、粗い並びで計算してから広げる
        rough = functional.interpolate(place, size=self.y.shape, mode="bilinear", align_corners=True).permute(0, 2, 3, 1)
        rows = torch.nonzero((look(self.moving[None, None], rough) > 0)[0, 0].any(1))[:, 0]
        if not len(rows):
            return still
        scale = size[0] / (len(self.y) - 1)
        top, bottom = max(0, math.floor((int(rows[0]) - 1) * scale)), min(size[0], math.ceil((int(rows[-1]) + 1) * scale) + 1)
        first, second, weight = self.fields(time)
        weight = look(weight[None, None], rough)
        band = still[..., top:bottom, :]
        base, change = place[..., top:bottom, :], 0.
        # 葉だけが揺れるときは、2 枚が同じ絵になる
        for field, strong in ((first, 1 - weight), (second, weight))[:2 if weight.any() else 1]:
            shift = look(field[None], rough)
            # 流れの元が水でなければ、その画素は元の絵のまま残す
            strong = strong * look(self.moving[None, None], rough + shift.permute(0, 2, 3, 1))
            shift, strong = (functional.interpolate(one, size=size, mode="bilinear", align_corners=True)[..., top:bottom, :] for one in (shift, strong))
            moved = functional.grid_sample(source, (base + shift).permute(0, 2, 3, 1), mode="bicubic", padding_mode="reflection", align_corners=False)
            change = change + (moved - band) * strong
        still = still.clone()
        still[..., top:bottom, :] = band + change
        return still
