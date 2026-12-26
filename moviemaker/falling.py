"""1 枚の絵の中で、雪、雨、花びらなどを動かす。AI 用の Python で動く。

絵に描かれた雪や花びらは止まっているので、カメラだけを動かすと、時間の止まった世界に見える。
落ちる物、漂う物を別に描いて重ねれば、絵を描き直さずに、場面に時間が流れる。

奥行きのある場所を落ちるように見せるため、1 粒ごとに遠さを決め、絵と同じカメラの式（parallax.render）で動かす。
絵の中の物より遠い粒は、その物に隠す。隠さないと、画面の表面に貼った模様に見える。
"""
import math
import re

# 種類ごとの、数、落ちる速さと横へ流れる速さ（1 秒に、画面の高さの半分の何倍か）、大きさ（画面の高さに対する割合）、濃さ、色。
KINDS = {
    "snow": dict(count=620, fall=.30, drift=.07, size=.0040, alpha=.92, colors=((255, 255, 255),)),
    "rain": dict(count=900, fall=3.4, drift=.42, size=.0010, alpha=.36, colors=((214, 224, 238),)),
    "petals": dict(count=110, fall=.26, drift=.30, size=.0095, alpha=.95, colors=((255, 214, 226), (252, 196, 214), (255, 232, 238))),
    "leaves": dict(count=60, fall=.34, drift=.26, size=.0135, alpha=.97, colors=((201, 92, 34), (222, 148, 48), (168, 58, 30), (188, 120, 42))),
    "sparks": dict(count=60, fall=-.42, drift=.10, size=.0022, alpha=.95, colors=((255, 170, 70), (255, 130, 40))),
    "fireflies": dict(count=26, fall=0., drift=0., size=.0034, alpha=.95, colors=((214, 255, 120),)),
}
LIGHTS = ("sparks", "fireflies")  # 自分で光る物。暗い所でも暗くせず、絵に足し合わせる
NEAREST, FARTHEST = 1.5, .4  # 粒の遠さ。絵の中の物は .45（遠い）〜1（近い）なので、いちばん手前の物より前にも降る
EDGE = 1.3  # 画面の外の、どこまで粒を置くか。端で急に現れないようにする

# 英語の指示から読む物。日本語は generate_ai.falling_asked が読む。
_SLOWLY = r"(?:(?:is|are|begins? to|starts? to)\s+)?(?:\w+ly\s+)?"
_DOWN = r"(?:fall|drift|swirl|flutter|float|scatter|danc|blow)(?:s|es|e|ing)?\b"
_BY_WIND = r"\b(?:falling|drifting|swirling|fluttering|floating|scattering|dancing|blowing)\s+(?:\w+\s+){0,2}"
_THROUGH = r"\b(?:in|under|through|falling|pouring|gentle|heavy)\s+(?:the\s+)?(?:falling\s+|heavy\s+|pouring\s+|light\s+)?"
_ENGLISH = (
    ("petals", rf"{_BY_WIND}(?:petals?|blossoms?)\b|\b(?:petals?|blossoms?)\s+{_SLOWLY}{_DOWN}"),
    ("leaves", rf"{_BY_WIND}leaves\b|\bleaves\s+{_SLOWLY}{_DOWN}"),
    ("snow", rf"\b(?:snowing|snowfall|snowstorm|blizzard|snowflakes?)\b|{_BY_WIND}snow\b|\bsnow\s+{_SLOWLY}{_DOWN}"
             rf"|{_THROUGH}snow\b(?!\s*-?(?:boots?|coats?|white|leopards?|man|men|board\w*|suits?|covered|capped))"),
    ("rain", rf"\b(?:raining|rainy|rainstorm|downpour)\b|{_THROUGH}rain\b(?!\s*(?:coats?|boots?|forest))|\brain\s+{_SLOWLY}(?:pour\w*|{_DOWN})"),
    ("fireflies", r"\bfireflies\b"),
    ("sparks", r"\b(?:flying\s+sparks|sparks\s+(?:fly|rising|flying)|(?:glowing|rising|floating|flying)\s+embers|embers\s+(?:rising|floating|flying|drifting))\b"),
)
_NEGATED = re.compile(r"\b(?:stars|no|not|without|never|before|after|stopped|isn't|aren't)\b[^,.;]*$", re.IGNORECASE)
_ENDED = re.compile(r"\s+(?:is|are|has|have|was|were)\s+(?:now\s+|just\s+)?(?:over|ended|stopped|gone|passed)\b", re.IGNORECASE)


def in_english(text):
    """英語の指示が頼んでいる、落ちる物の種類。無ければ空。"""
    for kind, pattern in _ENGLISH:
        for match in re.finditer(pattern, text, re.IGNORECASE):
            if not _NEGATED.search(text[:match.start()]) and not _ENDED.match(text, match.end()):
                return kind
    return ""


class Falling:
    """kind の粒の群れ。seed が同じなら、いつも同じ動きになる。"""

    def __init__(self, kind, size, seed, picture=None):
        import numpy as np
        self.kind, self.look, (self.width, self.height) = kind, KINDS[kind], size
        random = np.random.default_rng(seed)
        self.aspect = self.width / self.height
        # 粒の大きさは画面の高さで決まる。縦長の画面で同じ数を降らせると、狭い幅に詰まって濃くなる
        count = max(8, round(self.look["count"] * min(1.2, math.sqrt(self.aspect * 9 / 16))))
        # 遠い粒ほど多い。同じ広さの中に見える数は、離れるほど増えるため
        self.near = FARTHEST + (NEAREST - FARTHEST) * random.random(count) ** (2.4 if kind == "snow" else 1.8)
        self.x = random.uniform(-1, 1, count) * self.aspect * EDGE
        self.y = random.uniform(-1, 1, count) * EDGE
        self.phase = random.uniform(0, 2 * math.pi, (count, 3))
        self.pace = random.uniform(.75, 1.25, count)
        self.color = np.array(self.look["colors"], np.float32)[random.integers(len(self.look["colors"]), size=count)]
        # 夜の絵の雪を真っ白にすると、紙切れに見える。絵の明るい所に合わせて暗くする
        light = 1. if picture is None or kind in LIGHTS else float(np.percentile(np.asarray(picture.convert("L").resize((64, 64))), 92)) / 255
        self.color *= .42 + .58 * min(1., light * 1.15)
        self.order = np.argsort(self.near)

    def places(self, time):
        """time 秒の、粒の位置（絵の中心から。縦は -1〜1）と、向きと、濃さ。"""
        import numpy as np
        look, pace = self.look, self.pace * self.near
        wave = lambda seconds, column: np.sin(2 * math.pi * time / seconds * self.pace + self.phase[:, column])
        x, y = self.x + look["drift"] * pace * time, self.y + look["fall"] * pace * time
        strength = np.ones_like(x)
        if self.kind == "fireflies":
            x, y = x + .16 * wave(7, 0) + .05 * wave(3.1, 1), y + .10 * wave(9, 2) + .04 * wave(4.3, 0)
            strength = np.clip(wave(3.4, 1) * 1.3 + .1, 0, 1)
        elif self.kind != "rain":
            sway = dict(snow=.035, petals=.09, leaves=.11, sparks=.05)[self.kind] * self.near
            x, y = x + sway * wave(3.6, 0), y + sway * .35 * wave(2.3, 1)
        wide, tall = self.aspect * EDGE, EDGE
        x, y = (x + wide) % (2 * wide) - wide, (y + tall) % (2 * tall) - tall
        if self.kind == "sparks":  # 下の火から上がり、上へ行くほど消える
            strength = np.clip((y + .55) / 1.2, 0, 1) * (.65 + .35 * wave(.45, 2))
        return x, y, strength

    def paint(self, image, time, camera, margin, scene):
        """image（縦×横×3 の 0〜255、小数）に、time 秒の粒を重ねる。

        camera と margin は parallax.render と同じ。scene は、出力の枠の中の、絵の物の遠さ（縦×横）。
        """
        import numpy as np
        dx, dy, forward, still = camera
        x, y, strength = self.places(time)
        zoom = margin / (1 - forward * self.near)
        # 絵の位置から出力の位置を求める。render の式の逆
        px = ((x / self.aspect - dx * 2 * (self.near - still)) * zoom + 1) / 2 * self.width
        py = ((y - dy * 2 * (self.near - still)) * zoom + 1) / 2 * self.height
        rows, columns = scene.shape
        behind = scene[np.clip((py / self.height * rows).astype(int), 0, rows - 1), np.clip((px / self.width * columns).astype(int), 0, columns - 1)]
        strength = strength * np.clip((self.near - behind) / .06 + .5, 0, 1)
        for i in self.order:
            if strength[i] > .02:
                self._stamp(image, px[i], py[i], i, float(strength[i]), time)

    def _stamp(self, image, x, y, i, strength, time):
        import numpy as np
        near, look, kind = float(self.near[i]), self.look, self.kind
        radius = max(.55, look["size"] * self.height * near ** 1.4)
        blur = .7 + max(0., near - 1.05) * radius * 1.1  # 手前の粒は、ピントが外れてぼける
        if kind == "snow":
            blur = max(blur, radius * 1.1)  # 縁のくっきりした丸は、紙を丸めた物に見える
        if kind == "rain":
            # 1/45 秒の間に進む分だけ伸びる
            pace = float(self.pace[i]) * near
            half = (look["drift"] * pace * self.height / 4 / 45, look["fall"] * pace * self.height / 4 / 45)
        else:
            half = (0., 0.)
        reach = radius * (4 if kind in LIGHTS else 1) + blur * 2 + 1
        left, right = int(max(0, math.floor(x - abs(half[0]) - reach))), int(min(self.width, math.ceil(x + abs(half[0]) + reach) + 1))
        top, bottom = int(max(0, math.floor(y - abs(half[1]) - reach))), int(min(self.height, math.ceil(y + abs(half[1]) + reach) + 1))
        if left >= right or top >= bottom:
            return
        across, down = np.arange(left, right, dtype=np.float32) - x, (np.arange(top, bottom, dtype=np.float32) - y)[:, None]
        if kind == "rain":
            length = half[0] ** 2 + half[1] ** 2
            along = np.clip((across * half[0] + down * half[1]) / length, -1, 1)
            distance = np.hypot(across - along * half[0], down - along * half[1])
        elif kind in ("petals", "leaves"):
            turn = self.phase[i, 0] + time * 1.1 * float(self.pace[i])
            flat = .25 + .75 * abs(math.cos(self.phase[i, 1] + time * 2.3 * float(self.pace[i])))  # ひらひらと裏返る
            u, v = across * math.cos(turn) + down * math.sin(turn), down * math.cos(turn) - across * math.sin(turn)
            # 片方の端を細くすると、花びらと葉の形に見える
            distance = np.hypot(u, v / (flat * np.clip(.72 - .3 * u / radius, .25, 1.1)))
        else:
            distance = np.hypot(across, down)
        cover = np.clip((radius - distance) / blur + .5, 0, 1)
        thin = min(1., (radius / (radius + max(0., blur - .7))) ** 1.2)
        cover = cover * (strength * look["alpha"] * thin)
        patch = image[top:bottom, left:right]
        if kind in LIGHTS:
            glow = np.exp(-(distance / (radius * 1.7)) ** 2) * strength * .55
            patch += ((cover + glow)[..., None] * self.color[i])
            np.minimum(patch, 255, out=patch)
        else:
            patch += (self.color[i] - patch) * cover[..., None]
