"""試験のモジュールを、別々のプロセスで並べて動かす。使い方: python tools/run_tests.py test_a test_b ...

1 つのプロセスで順に動かすと、Windows の検査が 20 分の上限に届く。待つ時間の多い試験が多いので、並べると短くなる。
プロセスが途中で落ちたモジュールも、試験の失敗と同じに数える。落ちた物を、もう一度動かして通すことはしない。
"""
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

LIMIT = 600  # 秒。1 つのモジュールが固まったときに、どれかが分かるように止める


def run(module):
    began = time.monotonic()
    try:
        done = subprocess.run([sys.executable, "-m", "unittest", "-v", module], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=LIMIT)
        code, text = done.returncode, done.stdout
    except subprocess.TimeoutExpired as error:
        code, text = f"{LIMIT} 秒で終わりません", error.stdout or b""
    return module, code, text.decode("utf-8", "replace"), time.monotonic() - began


def main(modules):
    failed = []
    with ThreadPoolExecutor(max(2, os.cpu_count() or 2)) as pool:
        for work in as_completed([pool.submit(run, module) for module in modules]):
            module, code, text, seconds = work.result()
            print(f"===== {module}: {seconds:.0f} 秒、終了コード {code}\n{text}", flush=True)
            if code != 0:
                failed.append(f"{module}（{code}）")
    print(f"{len(modules)} モジュールのうち、落ちた物は {len(failed)} です。" + "".join(f"\n  {name}" for name in failed), flush=True)
    return 1 if failed or not modules else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
