"""モデルの大きいファイルの続きを、何本かの接続に分けて取得する。

配布元は、接続 1 本ごとの速さを抑えることがあり、つながる先によっても大きく違う。1 本のままだと、速い回線の PC でも、
数 GB に 40 分かかることがあった。1 本の速さを測り、遅いときだけ分ける。分けても速くならなければ、回線そのものが遅いので、
1 本に戻して、ほかの通信の分を空けておく。

取得した分は、始めから順に渡す。取りかけのファイルは、いつも途中までの続いた中身のままなので、続きからの取得も照合も変わらない。
"""
from collections import deque
from contextvars import copy_context
import threading
import time
from urllib.error import HTTPError

LANES = 4                  # 多いほど速いが、配布元に、混雑として断られやすい
PIECE = (2 * 1024 * 1024, 32 * 1024 * 1024)  # 1 回に頼む大きさの、下と上。先に届いた分は、順番が来るまでメモリーに置く
PIECE_SECONDS = 5          # 1 本で、これだけかかる大きさを頼む。小さいと、頼む回数が増え、断られやすい
WATCH = 5                  # 秒。速さを、これだけ測ってから決める
ROUNDS = 2.5               # 分けた物は、1 つずつ届くのにかかる時間の、これだけ分を測る
ENOUGH = 50_000_000        # 1 秒にこれだけ届いていれば、分けない
GAIN = 1.5                 # 分けて、これより速くならなければ、1 本に戻す
LEAST = 64 * 1024 * 1024   # 残りがこれより少なければ、分けない
RETRIES = (.5, 2)          # 秒。切れた 1 本だけを、これだけ待ってつなぎ直す
BUSY = (429, 503)
FAILURES = 5               # 分けた取得が、これだけ失敗したら、もう分けない


class Pace:
    """届く速さを測り、分けて取得するかを決める。1 回の取得で、ファイルをまたいで使う。"""

    def __init__(self):
        self.wide = self._off = self._judged = False
        self.speed = 0
        self._failures = 0
        self.begin()

    def begin(self):
        """接続を替えた。つなぐまでの時間を、速さに入れない。"""
        self._since, self._got = None, 0

    def lanes_for(self, left):
        """残り left バイトを、分けて取得するか。"""
        return self.wide and left >= LEAST

    def change(self, size, left, wide):
        """size バイト届いた。いまの接続（wide は、分けた物か）をやめて、別の形でつなぎ直すときだけ True。"""
        now = time.monotonic()
        if self._since is None:
            self._since = now
            return False
        self._got += size
        # 分けた物は、順番が来るまで渡せない。始めの分が届き終わる前に測ると、何本で取っていても、1 本と同じ速さに見える
        if self._off or now - self._since < (max(WATCH * 2, ROUNDS * self.piece() / self.speed) if wide and self.speed else WATCH):
            return False
        speed = self._got / (now - self._since)
        self.begin()
        if wide:
            if self._judged:
                return False
            self._judged = True
            self.wide = speed >= self.speed * GAIN
            self._off = not self.wide
            return self._off
        if speed >= ENOUGH or left < LEAST:
            return False
        self.speed, self.wide, self._judged = speed, True, False
        return True

    def failed(self):
        """分けた取得が切れた。1 本で続け、まだ遅ければ、また分ける。"""
        self._failures += 1
        self.wide = False
        self._off = self._failures >= FAILURES
        self.begin()

    def piece(self):
        return int(min(max(self.speed * PIECE_SECONDS, PIECE[0]), PIECE[1]))


class _Cut(Exception):
    def __init__(self, at, reason):
        super().__init__(str(reason))
        self.at, self.reason = at, reason


class _Piece:
    def __init__(self, start, end):
        self.start, self.end = start, end
        self.chunks, self.done, self.failure = deque(), False, None


class Lanes:
    """start から size までを、何本かで取得し、順に読ませる。切れたら、そこまでを渡して b"" を返す。

    open_at(場所) は、そこからの応答を開く。take(応答, 上限) は、届いた分（上限まで）と、切れたかを返す。check() は、中止なら例外を出す。"""

    def __init__(self, open_at, take, start, size, piece, check=lambda: None, count=LANES):
        self._open, self._take, self._check = open_at, take, check
        self._size, self._piece, self._count = size, piece, count
        self._next = start
        self._pieces = deque()
        self._changed = threading.Condition()
        self._stopped = False
        for _ in range(count):
            # 取得の窓口は、接続先の決め方を ContextVar で受け取る。スレッドには引き継がれないので、写して渡す
            threading.Thread(target=copy_context().run, args=(self._work,), name="model-lane", daemon=True).start()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def close(self):
        with self._changed:
            self._stopped = True
            self._pieces.clear()
            self._changed.notify_all()

    def _claim(self):
        """次に取得する所。先に進み過ぎるとメモリーを使うので、渡し終えていない分が本数に届いたら待つ。"""
        with self._changed:
            while not self._stopped and len(self._pieces) >= self._count and self._next < self._size:
                self._changed.wait()
            if self._stopped or self._next >= self._size:
                return None
            piece = _Piece(self._next, min(self._next + self._piece, self._size))
            self._next = piece.end
            self._pieces.append(piece)
            self._changed.notify_all()
            return piece

    def _work(self):
        while piece := self._claim():
            failure, at = None, piece.start
            for wait in (*RETRIES, None):
                try:
                    at = self._fetch(piece, at)
                    failure = None
                    break
                except _Cut as cut:
                    at, failure = cut.at, cut.reason
                if wait is None or self._stopped or isinstance(failure, HTTPError) and failure.code in BUSY:
                    break  # 混雑で断られたときは、本数を減らす。続けて頼むと、断られる時間が延びる
                time.sleep(wait)
            with self._changed:
                piece.done, piece.failure = True, failure
                if failure:
                    self._next = self._size  # 渡せない先を、取りに行かない
                self._changed.notify_all()
            if failure:
                return

    def _fetch(self, piece, at):
        """piece の、at からの分を取得する。切れたら、どこまで取れたかを _Cut で伝える。"""
        try:
            with self._open(at) as src:
                while at < piece.end and not self._stopped:
                    chunk, cut = self._take(src, piece.end - at)
                    at += len(chunk)
                    if chunk:
                        with self._changed:
                            piece.chunks.append(chunk)
                            self._changed.notify_all()
                    if (cut or not chunk) and at < piece.end:
                        raise ConnectionError("途中で切れました")
        except Exception as exc:  # どの失敗でも、1 本の取得に戻して続ける。理由は、そちらで伝わる
            raise _Cut(at, exc) from exc
        return at

    def read(self, _size=-1):
        """次の分。終わりか、切れたときは b""。"""
        while True:
            self._check()
            with self._changed:
                head = self._pieces[0] if self._pieces else None
                if head and head.chunks:
                    return head.chunks.popleft()
                if head and head.done:
                    if head.failure:
                        return b""
                    self._pieces.popleft()
                    self._changed.notify_all()
                    continue
                if head is None and self._next >= self._size:
                    return b""
                self._changed.wait(.2)
