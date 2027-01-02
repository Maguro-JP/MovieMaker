"""作成の全体が、どこまで進んだか（0〜100）。

作成の知らせは「場面 2 / 4　生成」「6 / 30 ステップ」のような文だけで、全体のどの辺りかは読む人が数えていた。
ここでは、その文から全体の割合を出す。段ごとの重さは分からないので目安だが、戻らないことと、終わるまで 100 にならないことは守る。"""
from __future__ import annotations

import re

_SCENE = re.compile(r"^場面 (\d+) / (\d+)(?:（[^）]*）)?(?:　|$)")  # 2 場面目からは、残り時間が付く
_COUNT = re.compile(r"(\d+) / (\d+)(?: 枚| ステップ)?")
_NEW_STAGE = 0.04  # 数の無い段が 1 つ替わるごとに進める分
_TOP = 0.97  # 終わったと言われるまでの上限


class Share:
    def __init__(self, work=()):
        """work は、場面ごとの手間の並び。場面の数と合わないときは、どの場面も同じとみなす。"""
        self._work = list(work)
        self._done = 0.0
        self._scene = (1, 1)
        self._inside = 0.0
        self._titles: set[str] = set()

    @property
    def percent(self) -> int:
        return 100 if self._done >= 1 else int(self._done * 100)

    def tell(self, title, detail) -> int:
        """段の知らせを 1 つ受けて、全体の割合を返す。"""
        title, detail = str(title), str(detail)
        found = _SCENE.match(title)
        # 番号の無い知らせ（「きれいな絵」の進み、「要確認」）は、いま作っている場面の物
        scene = (int(found[1]), max(int(found[2]), 1)) if found else self._scene
        if scene != self._scene:
            self._scene, self._inside, self._titles = scene, 0.0, set()
        counted = _COUNT.fullmatch(detail)
        if counted and int(counted[2]) > 0:
            inside = 0.1 + 0.8 * min(int(counted[1]) / int(counted[2]), 1)
        else:
            self._titles.add(title)
            inside = min(_NEW_STAGE * len(self._titles), 0.5)
        self._inside = max(self._inside, inside)
        at, count = self._scene
        at = min(max(at, 1), count)
        work = self._work if len(self._work) == count else [1] * count
        whole = (sum(work[:at - 1]) + work[at - 1] * min(self._inside, _TOP)) / sum(work)
        self._done = max(self._done, min(whole, _TOP))
        return self.percent

    def finish(self) -> int:
        self._done = 1.0
        return 100
