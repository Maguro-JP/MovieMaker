"""AI 用の環境に入れる部品の版と、入れ方、動くかの確かめ方。

「AI の準備」（gpu_setup）と、インストーラーに同梱する一式を作る tools/build_ai_python.py が、同じ物を使う。
画面や手順を持つ gpu_setup はよく変わるので、分けておく。ここを変えた PR でだけ、一式を作って入れる重い確認が動く。
"""
import os
import urllib.request

from . import net_route

PYTHON = "3.12"  # 同梱の Python。部品（C の部品）は、この版でしか読めない
# 取得先は 2 つとも、版と Python が同じなら、要る部品も同じ（wheel の METADATA の Requires-Dist で確かめた）。
# だから、CPU 版を入れた一式に GPU 用を足すときは、PyTorch の wheel 1 つだけを入れればよい
TORCH = ["torch==2.8.0", "--index-url", "https://download.pytorch.org/whl/cu128"]
CPU_TORCH = ["torch==2.8.0", "--index-url", "https://download.pytorch.org/whl/cpu"]
# 専用の Python の隣へ置く、Visual C++ の DLL（msvc-runtime が、環境の Scripts へ入れる物のうち、使う物）
RUNTIME_DLLS = ("vcruntime140.dll", "vcruntime140_1.dll", "vcruntime140_threads.dll", "msvcp140.dll", "msvcp140_1.dll",
                "msvcp140_2.dll", "msvcp140_atomic_wait.dll", "msvcp140_codecvt_ids.dll", "concrt140.dll", "vcomp140.dll")
IMPORTS = ("import torch, onnxruntime, sentencepiece; "
           "from diffusers import LTXConditionPipeline, WanImageToVideoPipeline, LTXImageToVideoPipeline, WanVACEPipeline")
# CPU 用は GPU を求めない。CPU で動かす AI 作画と相談の部品が読めて、計算が 1 回通ることを見る
CPU_CHECK = (IMPORTS + "; from diffusers import StableDiffusionPipeline; "
             "from transformers import AutoModelForCausalLM; assert float(torch.ones(2).sum()) == 2.0")
PIP = ["-m", "pip", "install", "--disable-pip-version-check"]


def beside_command(python, folder, torch):
    """同梱の一式には触れずに、torch だけを folder に入れるコマンド。folder を PYTHONPATH に渡すと、一式の物より先に読まれる。

    --upgrade は、入れる途中で切れた前の回の残りがあるときに、残りを使わずに置き換えさせるため（無いと、残したまま成功と答える）。
    """
    return [str(python), *PIP, "--no-deps", "--no-compile", "--upgrade", "--target", str(folder), *torch]


def isolated_env(env):
    """準備のコマンドに渡す環境変数。この PC の Python・pip・uv の設定（user = true、別の取得先など）を持ち込まない。

    取得した物の置き場、中継サーバー、証明書は、その PC でつなぐために要る物なので残す。
    """
    kept = {}
    for name, value in env.items():
        key = name.upper()
        if net_route.is_dead(key, value):
            continue
        if key.startswith(("PYTHON", "PIP_", "UV_")) and key not in ("PIP_CACHE_DIR", "PIP_PROXY", "PIP_CERT"):
            continue
        kept[name] = value
    # pip の設定ファイルは、os.devnull を指すと 1 つも読まれない。部品は、PC で組み立てる物（コンパイラーが要る）を選ばせない
    kept.update(PIP_CONFIG_FILE=os.devnull, PIP_DEFAULT_TIMEOUT="60", PIP_RETRIES="8", PIP_NO_INPUT="1",
                # よく切れる回線でも、数 GB の取得を、切れた所から続ける（pip の初期値は 5 回）
                PIP_RESUME_RETRIES="50",
                PIP_ONLY_BINARY=":all:", UV_NO_CONFIG="1", UV_HTTP_TIMEOUT="60", UV_HTTP_RETRIES="6",
                PYTHONSAFEPATH="1", PYTHONNOUSERSITE="1",
                # 出力を UTF-8 にそろえ、すぐに流す（末尾の表示が止まって見えないように）
                PYTHONIOENCODING="utf-8", PYTHONUTF8="1", PYTHONUNBUFFERED="1")
    for scheme, proxy in urllib.request.getproxies().items():
        if scheme in ("http", "https"):  # uv は、環境変数の中継サーバーだけを見る
            kept.setdefault(f"{scheme.upper()}_PROXY", proxy)
    return kept
