"""試験のモジュールを、別々のプロセスで並べて動かす。使い方: python tools/run_tests.py [--h3] test_a test_b ...

--h3 を付けると、MiniMax H3 の動く PC（Windows、メモリーと空きは十分）と同じ答えで動かす。初めの生成モデルが替わるので、
Linux の手元だけで通り、Windows の検査で落ちる試験が、push の前に見つかる。

1 つのプロセスで順に動かすと、Windows の検査が 20 分の上限に届く。待つ時間の多い試験が多いので、並べると短くなる。
プロセスが途中で落ちたモジュールも、試験の失敗と同じに数える。落ちた物を、もう一度動かして通すことはしない。
"""
import os
import subprocess
import sys
import tempfile
import time
from contextlib import nullcontext
from concurrent.futures import ThreadPoolExecutor, as_completed

H3_PC = """import collections, shutil, sys, unittest
sys.path.insert(0, ".")
from moviemaker import fine_model_store, minimax_h3
minimax_h3.WINDOWS = True
fine_model_store.total_memory = lambda: 32 * 2 ** 30
usage, Usage = shutil.disk_usage, collections.namedtuple("usage", "total used free")
shutil.disk_usage = lambda path: Usage(*usage(path)[:2], max(usage(path)[2], 90 * 10 ** 9))
unittest.main(module=None, argv=["unittest"] + sys.argv[1:])
"""
LIMIT = 600  # 秒。1 つのモジュールが固まったときに、どれかが分かるように止める


def run(module, place, h3=False):  # place は、一時のファイルの置き場。無ければ、いつもの場所
    began = time.monotonic()
    try:
        done = subprocess.run([sys.executable, *(("-c", H3_PC) if h3 else ("-m", "unittest")), "-v", module], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=LIMIT,
                              env={**os.environ, **(dict.fromkeys(("TMPDIR", "TEMP", "TMP"), place) if place else {})})
        code, text = done.returncode, done.stdout
    except subprocess.TimeoutExpired as error:
        code, text = f"{LIMIT} 秒で終わりません", error.stdout or b""
    return module, code, text.decode("utf-8", "replace"), time.monotonic() - began


def main(modules):
    h3 = "--h3" in modules
    modules = [module for module in modules if module != "--h3"]
    failed = []
    # 試験が消し忘れた物は、動かすたびにたまって空きを使い切る。1 つのフォルダーに集めて、終わりに消す。
    # Windows では集めない。場所の名前が長くなり、画面に出る文が替わる。検査の PC は 1 回ごとに捨てるので、たまらない
    with (nullcontext() if os.name == "nt" else tempfile.TemporaryDirectory(prefix="mm", ignore_cleanup_errors=True) as place,
          ThreadPoolExecutor(max(2, os.cpu_count() or 2)) as pool):
        for work in as_completed([pool.submit(run, module, place, h3) for module in modules]):
            module, code, text, seconds = work.result()
            print(f"===== {module}: {seconds:.0f} 秒、終了コード {code}\n{text}", flush=True)
            if code != 0:
                failed.append(f"{module}（{code}）")
    print(f"{len(modules)} モジュールのうち、落ちた物は {len(failed)} です。" + "".join(f"\n  {name}" for name in failed), flush=True)
    return 1 if failed or not modules else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
