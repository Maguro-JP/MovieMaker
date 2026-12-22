"""実モデルの画像生成プロバイダ（diffusers / Stable Diffusion 系）。

`moviemaker.provider.KeyframeProvider` の形（thumbnail / keyframes）を
実装し、指示をそのままプロンプトとしてモデルへ渡す。翻訳・整形・
固定文の追加はしない（渡した内容は self.records にそのまま残すので、
指示がモデルへ届いているかを後から確かめられる）。

torch / diffusers の import は生成が実際に要る時点まで遅らせる。
このモジュールを import しただけでは torch は読み込まれないので、
本体（標準ライブラリのみ）の試験はシステム python3 でそのまま通る。
実モデルで動かすときは、torch / diffusers / transformers の入った
環境（moviemaker-venv 等）で実行すること。

生成は CPU 前提で、反復確認が軽く回る既定にしてある
（steps=12、生成サイズは長辺 512）。重くしたいときだけ引数で上げる。
演出（作っているところを見せる等）や検品（合否判定・直し）は
このプロバイダの仕事ではない。生成と記録だけを行う。

重みの読み込みは safetensors 形式だけに限る（from_pretrained に
use_safetensors=True を明示）。safetensors が無いモデルは読み込み
エラーで止まる。pickle 形式の重みは読み込み時にコードを実行しうる
ため使わない。trust_remote_code も有効にしない（独自コード付きの
リポジトリは使わない）。

HuggingFace への接続は、モデル取得のときだけに限る。取得済みの
モデルでは HF_HUB_OFFLINE / TRANSFORMERS_OFFLINE を有効にして
読み込み時の更新確認（HEAD リクエスト）すら行わせない。取得時も
HF_HUB_DISABLE_TELEMETRY=1 でテレメトリを止め、
HF_HUB_DISABLE_XET=1 で Xet 経路（別ホストへの接続）を使わず
通常の HTTPS 取得に寄せる。推論はすべてローカルで、指示文や
生成した絵が外へ送られることはない（このコードにアップロード系
の呼び出しは無い）。

読み込みに失敗したときは ModelLoadError（RuntimeError）で止める。
ライブラリ未導入・未取得・safetensors 無しのどれに当たるかを
文に含めるので、CLI と画面はそれをそのまま理由として出せる。
"""
from __future__ import annotations

from .broken_detect import PROFILES, is_black_frame, judge_frame
from .frames import Frame, resize
from .model_paths import shared_hub_dir
from .provider import source_keyframes

DEFAULT_MODEL_ID = "stable-diffusion-v1-5/stable-diffusion-v1-5"
# 既定のモデルは版を固定する。上流の更新で中身や形式が変わり、生成が壊れるのを防ぐ。
# 利用者が指定したモデル（フォルダーや別の名前）は固定しない。
PINNED_REVISIONS = {DEFAULT_MODEL_ID: "451f4fe16113bff5a5d2269ed5ad43b0592e9a14"}


def _revision_kwargs(model_id):
    revision = PINNED_REVISIONS.get(model_id)
    return {"revision": revision} if revision else {}

# 黒フレーム引き直しの上限（第7班の実測: 現行既定の連鎖 img2img・
# seed 連番・strength 0.45 では、seed と strength の組み合わせで
# 真っ黒なキーフレームが出る経路がある）。引き直しの seed は
# 元の seed に RETRY_SEED_STEP * 試行番号 を足して変える
# （連番の種と衝突しない間隔）。
MAX_BLACK_RETRIES = 2
RETRY_SEED_STEP = 1000

# HF への接続方針を表す環境変数。_apply_hub_env が読み込みのたびに
# 決め直す。基準（最初に触れた時点の値）はプロセス内で 1 回だけ覚える。
_HF_OFFLINE_KEYS = ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE")
_HF_ENV_KEYS = _HF_OFFLINE_KEYS + ("HF_HUB_DISABLE_TELEMETRY",
                                   "HF_HUB_DISABLE_XET")
_hf_env_baseline: dict | None = None


def _apply_hub_env(local_only: bool) -> None:
    """HF への接続方針を環境変数に反映する。

    テレメトリと Xet の無効化は常時有効にする締め（利用者の設定より
    優先する）。オフラインの 2 つは取得済みかどうかで決め直し、
    未取得なら基準（利用者が設定した値、無ければ未設定）に戻す。
    戻し忘れると、取得済みモデルを読んだ後のプロセスがオフラインの
    ままになり、未取得モデルの取得へ行けなくなる。
    """
    global _hf_env_baseline
    import os
    if _hf_env_baseline is None:
        _hf_env_baseline = {key: os.environ.get(key) for key in _HF_ENV_KEYS}
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    os.environ["HF_HUB_DISABLE_XET"] = "1"
    for key in _HF_OFFLINE_KEYS:
        if local_only:
            os.environ[key] = "1"
        elif _hf_env_baseline[key] is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = _hf_env_baseline[key]


class ModelLoadError(RuntimeError, OSError):
    """モデルの読み込みに失敗した理由を、利用者にそのまま見せられる
    文で運ぶ例外。元の例外は __cause__ につなぐ。

    CLI は RuntimeError を「失敗: 理由」で返し、画面はこの文を
    そのまま失敗表示に出す。原因の切り分け（ライブラリ未導入 /
    未取得 / safetensors 無し）は、情報を持っている読み込み側で
    ここで行う。

    OSError も継承するのは、読み込み失敗を OSError として捕まえる
    既存の呼び出し側・試験との互換のため。ファイルが無い場合の
    専用型は ModelLoadNotFoundError。
    """


class ModelLoadNotFoundError(ModelLoadError, FileNotFoundError):
    """モデルファイルが見つからなかった場合の ModelLoadError。

    FileNotFoundError として捕まえる呼び出し側との互換を保つ。
    """


class _SeedGenerator:
    """pipeline_factory 注入時（試験用）に torch の Generator の代わりに
    渡す最小の受け皿。seed の値をそのまま保持する。

    実経路では torch.Generator を使う。factory が指定された場合は
    torch を import しない決まりなので、こちらで seed を運ぶ。
    """

    def __init__(self, seed: int):
        self.seed = seed

    def manual_seed(self, seed: int) -> "_SeedGenerator":
        self.seed = seed
        return self


class DiffusersProvider:
    """diffusers のパイプラインでサムネイルとキーフレームを生成する。

    - thumbnail: テキスト→画像で 1 枚。source がある場合は既存
      プロバイダと同じく source のコピーを返す（元絵が基準）。
    - keyframes: source がある場合は provider.source_keyframes を使う。
      無い場合は 1 枚目を txt2img で作り、2 枚目以降は直前の
      キーフレームを img2img（strength、seed+番号）で進める。
    - サムネイルとキーフレーム 1 枚目は同じ生成なので使い回す
      （pipeline は thumbnail → keyframes の順に呼ぶが、txt2img は
      1 回しか走らない）。
    - パイプラインは遅延読み込み＋使い回し。img2img は txt2img と
      部品を共有する（AutoPipelineForImage2Image.from_pipe）。
    - 生成直後にほぼ全面が黒い絵を検出したら、seed を変えて
      引き直す（上限 black_retries 回）。それでも黒ければ、記録に
      black_frame として明記してその絵を採用する。
    - 生成した絵は broken_detect で判定し、結果を記録の check に
      残す。今回の統合では記録までで、判定による除外や自動の
      引き直しはしない。
    """

    name = "diffusers"

    def __init__(self, model_id: str = DEFAULT_MODEL_ID,
                 prompt: str | None = None,
                 negative_prompt: str = "",
                 seed: int = 41,
                 steps: int = 12,
                 guidance_scale: float = 7.5,
                 strength: float = 0.45,
                 offload: bool = False,
                 gen_long_side: int = 512,
                 check_profile: str = "scenery",
                 black_retries: int = MAX_BLACK_RETRIES,
                 pipeline_factory=None):
        if steps <= 0:
            raise ValueError("steps は正の数で指定してください")
        if not 0.0 < strength <= 1.0:
            raise ValueError("strength は 0 より大きく 1 以下で指定してください")
        if gen_long_side < 8:
            raise ValueError("gen_long_side は 8 以上で指定してください")
        if check_profile not in PROFILES:
            raise ValueError(
                f"check_profile は {' / '.join(PROFILES)} のどれかで"
                "指定してください")
        if black_retries < 0:
            raise ValueError("black_retries は 0 以上で指定してください")
        self.model_id = model_id
        self.prompt = prompt
        self.negative_prompt = negative_prompt
        self.seed = seed
        self.steps = steps
        self.guidance_scale = guidance_scale
        self.strength = strength
        self.offload = offload
        self.gen_long_side = gen_long_side
        self.check_profile = check_profile
        self.black_retries = black_retries
        self._pipeline_factory = pipeline_factory
        # 実際にモデルへ渡した内容の記録（生成マニフェストの元）。
        self.records: list[dict] = []
        self._pipes: dict[str, object] = {}
        # 最初の 1 枚（生成サイズの Frame）と、その生成記録・使われた
        # 役（thumbnail / keyframe）の使い回し置き場。
        self._first_cache: dict[tuple, dict] = {}

    # -- プロンプトと生成サイズ --------------------------------------

    def _prompt_for(self, instruction: str) -> str:
        """モデルへ渡すプロンプト。上書きが無ければ指示をそのまま使う。"""
        return self.prompt if self.prompt is not None else instruction

    def _gen_size(self, width: int, height: int) -> tuple[int, int]:
        """生成サイズ。長辺が gen_long_side になるようアスペクトを保ち、
        8 の倍数にそろえる（モデルの都合）。"""
        scale = self.gen_long_side / max(width, height)
        gw = max(8, int(round(width * scale / 8.0)) * 8)
        gh = max(8, int(round(height * scale / 8.0)) * 8)
        return gw, gh

    # -- パイプライン（遅延＋使い回し） -------------------------------

    def _pipe(self, kind: str):
        if kind in self._pipes:
            return self._pipes[kind]
        if self._pipeline_factory is not None:
            pipe = self._pipeline_factory(kind, self.model_id)
        elif kind == "txt2img":
            pipe = self._load_txt2img()
        else:
            from diffusers import AutoPipelineForImage2Image
            pipe = AutoPipelineForImage2Image.from_pipe(self._pipe("txt2img"))
        self._pipes[kind] = pipe
        return pipe

    def _hub_local_only(self) -> bool:
        """共有と従来キャッシュをネット接続せず確認する。"""
        import os
        self._cached_hub_dirs = []
        if os.path.isdir(self.model_id):
            self._cached_hub_dirs = [None]
            return True
        preferred = shared_hub_dir()
        candidates = (preferred, None) if preferred is not None else (None,)
        try:
            from huggingface_hub import snapshot_download
        except ImportError:
            return False
        for cache_dir in candidates:
            cache = {"cache_dir": cache_dir} if cache_dir is not None else {}
            try:
                snapshot_download(self.model_id, local_files_only=True,
                                  **_revision_kwargs(self.model_id), **cache)
            except (OSError, ValueError):
                continue
            self._cached_hub_dirs.append(cache_dir)
        return bool(self._cached_hub_dirs)

    def _load_error(self, exc: Exception, local_only: bool) -> ModelLoadError:
        """読み込み失敗の例外を、原因が分かる ModelLoadError に直す。"""
        if isinstance(exc, ImportError):
            return ModelLoadError(
                "実モデル用のライブラリ（torch / diffusers）が入って"
                "いません。torch / diffusers / transformers の入った"
                "環境（moviemaker-venv 等）で実行してください"
                f"（詳細: {exc}）")
        detail = str(exc)
        if isinstance(exc, FileNotFoundError):
            return ModelLoadNotFoundError(
                f"モデル {self.model_id} のファイルが見つかりません"
                f"（詳細: {detail}）")
        if "safetensors" in detail.lower():
            return ModelLoadError(
                f"モデル {self.model_id} には safetensors 形式の重みが"
                "無いため読み込めません（安全のため、safetensors 形式の"
                f"重みがあるモデルだけを使います。詳細: {detail}）")
        if local_only:
            return ModelLoadError(
                f"モデル {self.model_id} の読み込みに失敗しました。"
                f"取得済みのファイルが壊れている可能性があります（詳細: {detail}）")
        return ModelLoadError(
            f"モデル {self.model_id} を取得・読み込みできませんでした。"
            "まだ取得できていないか、取得の通信に失敗した可能性が"
            f"あります（詳細: {detail}）")

    def _load_txt2img(self):
        # 接続方針は読み込みのたびに決め直す（_apply_hub_env）。
        # 取得済みの実行では HF へ一切接続しない（更新確認の
        # HEAD リクエストも含む）。local_files_only も明示する。
        local_only = self._hub_local_only()
        _apply_hub_env(local_only)
        try:
            import torch
            from diffusers import AutoPipelineForText2Image
            # キャッシュの確認と実読込の path を一致させる。未取得時の
            # 新規ダウンロードは共有側だけ。壊れた共有の候補があっても、
            # 従来キャッシュに完全なモデルがあればオフラインで読める。
            if local_only:
                choices = getattr(self, "_cached_hub_dirs", None) or [None]
            else:
                choices = [shared_hub_dir()]
            for index, cache_dir in enumerate(choices):
                cache = {"cache_dir": cache_dir} if cache_dir is not None else {}
                try:
                    # trust_remote_code は渡さない。重みは safetensors のみ。
                    pipe = AutoPipelineForText2Image.from_pretrained(
                        self.model_id, torch_dtype=torch.float32, use_safetensors=True,
                        local_files_only=local_only, **_revision_kwargs(self.model_id), **cache)
                except OSError:
                    if index + 1 == len(choices):
                        raise
                else:
                    break
        except Exception as exc:
            raise self._load_error(exc, local_only) from exc
        # enable_model_cpu_offload は加速器（CUDA 等）が前提で、CPU のみの
        # 環境では RuntimeError になる（クラウド側の Actions 初回実行で
        # 確認）。offload を指定しても加速器が無ければ CPU に置く。
        if self.offload and torch.cuda.is_available():
            pipe.enable_model_cpu_offload()
        else:
            pipe = pipe.to("cpu")
        return pipe

    def _generator(self, seed: int):
        if self._pipeline_factory is not None:
            return _SeedGenerator(seed)
        import torch
        return torch.Generator(device="cpu").manual_seed(seed)

    # -- PIL 画像 ↔ Frame ---------------------------------------------

    @staticmethod
    def _to_frame(image) -> Frame:
        rgb = image.convert("RGB")
        w, h = rgb.size
        return Frame(w, h, rgb.tobytes())

    @staticmethod
    def _to_pil(frame: Frame):
        from PIL import Image
        return Image.frombytes("RGB", (frame.width, frame.height),
                               bytes(frame.data))

    @staticmethod
    def _fit(frame: Frame, width: int, height: int) -> Frame:
        if frame.width == width and frame.height == height:
            return frame.copy()
        return resize(frame, width, height)

    # -- 生成 ----------------------------------------------------------

    def _record(self, stage: str, index: int, prompt: str, seed: int,
                gw: int, gh: int, strength: float | None = None,
                output_size: tuple[int, int] | None = None) -> dict:
        # width / height はモデルへ渡した生成サイズ。実際に返る絵の
        # 大きさ（要求サイズへそろえた後の寸法）は output_width /
        # output_height に分けて残す。生成サイズだけだと、出来上がった
        # キーフレームやサムネイルの実寸と記録が食い違って見える。
        record = {
            "stage": stage,
            "index": index,
            "model": self.model_id,
            "prompt": prompt,
            "negative_prompt": self.negative_prompt,
            "seed": seed,
            "steps": self.steps,
            "guidance_scale": self.guidance_scale,
            "width": gw,
            "height": gh,
        }
        if output_size is not None:
            record["output_width"], record["output_height"] = output_size
        if strength is not None:
            record["strength"] = strength
        return record

    def _retry_black(self, base_seed: int, make) -> tuple[Frame, list[int], bool]:
        """make(seed) で生成し、黒フレームなら seed を変えて引き直す。

        第7班の実測で、seed × strength の組み合わせによっては
        img2img が真っ黒な絵を返す経路が確認されている。生成直後に
        ほぼ全面が黒い絵を検出したら、seed を変えて引き直す。
        引き直しは self.black_retries 回まで。それでも黒ければ
        その絵を採用し、記録側で black_frame として明記する
        （呼び出し側の _decorate_record が行う）。

        戻り値: (採用した Frame, 試した seed の列, 最後まで黒かったか)。
        """
        attempts: list[int] = []
        frame: Frame | None = None
        black = True
        for n in range(self.black_retries + 1):
            seed = base_seed + RETRY_SEED_STEP * n
            attempts.append(seed)
            frame = make(seed)
            black = is_black_frame(frame)
            if not black:
                break
        return frame, attempts, black

    def _decorate_record(self, record: dict, frame: Frame,
                         attempts: list[int], black: bool) -> None:
        """生成記録へ、黒フレーム引き直しの結果と壊れ検出の結果を足す。

        - black_retries / seed_attempts: 引き直しが起きたときだけ。
          record の "seed" は採用した絵の seed になる。
        - black_frame: 上限まで引き直しても黒かったときに True。
          黒いキーフレームが混ざったことが記録から分かるようにする。
        - check: 第21班の壊れ検出（broken_detect）の判定をそのまま
          残す。今回の統合では記録までで、判定による除外や自動の
          引き直しはしない。
        """
        if len(attempts) > 1:
            record["black_retries"] = len(attempts) - 1
            record["seed_attempts"] = list(attempts)
        if black:
            record["black_frame"] = True
        record["check"] = judge_frame(frame, self.check_profile)

    def _first_gen(self, instruction: str, width: int, height: int,
                   stage: str, index: int) -> Frame:
        """最初の 1 枚を生成サイズで返す。サムネイルとキーフレーム
        1 枚目で共用し、生成は 1 回だけにする。"""
        prompt = self._prompt_for(instruction)
        gw, gh = self._gen_size(width, height)
        key = (prompt, gw, gh)
        entry = self._first_cache.get(key)
        if entry is None:
            pipe = self._pipe("txt2img")

            def make(seed: int) -> Frame:
                result = pipe(prompt=prompt,
                              negative_prompt=self.negative_prompt,
                              num_inference_steps=self.steps,
                              guidance_scale=self.guidance_scale,
                              width=gw, height=gh,
                              generator=self._generator(seed))
                return self._to_frame(result.images[0])

            frame, attempts, black = self._retry_black(self.seed, make)
            record = self._record(stage, index, prompt, attempts[-1], gw, gh,
                                  output_size=(width, height))
            self._decorate_record(record, frame, attempts, black)
            self.records.append(record)
            entry = {"frame": frame,
                     "record": record, "roles": set()}
            self._first_cache[key] = entry
        # 最初の 1 枚はサムネイルとキーフレーム 0 枚目で兼用される。
        # 記録は生成した呼び出し側の stage で 1 件だけ残るため、両方に
        # 使われたことが記録から分かるよう、両役が揃った時点で
        # shared_roles をその記録へ足す（片方だけの利用では足さない）。
        entry["roles"].add(stage)
        if entry["roles"] == {"thumbnail", "keyframe"}:
            entry["record"]["shared_roles"] = ["thumbnail", "keyframe"]
        return entry["frame"]

    # -- KeyframeProvider の形 -----------------------------------------

    def thumbnail(self, instruction: str, width: int, height: int,
                  source: Frame | None) -> Frame:
        if source is not None:
            return source.copy()
        gen = self._first_gen(instruction, width, height, "thumbnail", 0)
        return self._fit(gen, width, height)

    def keyframes(self, instruction: str, count: int, width: int, height: int,
                  source: Frame | None) -> list[Frame]:
        if count < 2:
            raise ValueError("キーフレームは 2 枚以上必要です")
        if source is not None:
            return source_keyframes(source, count)
        prompt = self._prompt_for(instruction)
        gw, gh = self._gen_size(width, height)
        gen = self._first_gen(instruction, width, height, "keyframe", 0)
        frames = [self._fit(gen, width, height)]
        for i in range(1, count):
            pipe = self._pipe("img2img")
            prev = gen

            def make(seed: int, pipe=pipe, prev=prev) -> Frame:
                result = pipe(prompt=prompt,
                              negative_prompt=self.negative_prompt,
                              image=self._to_pil(prev),
                              strength=self.strength,
                              num_inference_steps=self.steps,
                              guidance_scale=self.guidance_scale,
                              generator=self._generator(seed))
                return self._to_frame(result.images[0])

            frame, attempts, black = self._retry_black(self.seed + i, make)
            record = self._record("keyframe", i, prompt, attempts[-1], gw, gh,
                                  strength=self.strength,
                                  output_size=(width, height))
            self._decorate_record(record, frame, attempts, black)
            self.records.append(record)
            gen = frame
            frames.append(self._fit(gen, width, height))
        return frames
