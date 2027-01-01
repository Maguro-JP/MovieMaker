"""Reproducible local acting instructions. Never open a file named by imported JSON."""
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
import os
from pathlib import Path
import secrets

from . import debuglog
from .atomic_output import atomic_output, mark_unfinished, publish_new_file, unmark_unfinished
from .portrait import CHECKSUM, SR_HASH
from .save_location import usable_path, work_folder


def new_seed():
    """待機の動きに使う、新しいシード。"""
    return secrets.randbelow(2147483647) + 1


@dataclass(frozen=True)
class MotionPlan:
    source_sha256: str
    eyes: tuple
    direction: int
    smile: bool
    seconds: int
    full: bool = False
    nod: bool = False
    strength: int = 100
    hd: bool = False
    breeze: int = 0
    seed: int | None = None  # 揺れとまばたきの間合い。None は、シードを持たない前の設定で、そのときの動きのまま

    def __post_init__(self):
        if (not isinstance(self.eyes,tuple) or len(self.eyes)!=4 or
                any(type(v) is not int or v<0 for v in self.eyes) or
                any(type(v) is not bool for v in (self.smile,self.full,self.nod,self.hd)) or
                any(type(v) is not int for v in (self.direction,self.seconds,self.strength)) or
                type(self.breeze) is not int or not 0<=self.breeze<=100 or (self.breeze and not self.full) or
                (self.seed is not None and (type(self.seed) is not int or not 0<=self.seed<=2147483647)) or
                self.direction not in (-1,0,1) or not 3<=self.seconds<=6 or
                not 25<=self.strength<=140 or (self.full and self.hd)):
            raise ValueError("動作設定に無効な値があります。")

    def save(self,path):
        content = json.dumps(dict(version=1, model_sha256=CHECKSUM,
                                  sr_sha256=SR_HASH if self.hd else None,
                                  fps=24, settings=asdict(self)),indent=2)
        atomic_output(path,lambda tmp:Path(tmp).write_text(content,encoding="utf8"),
                      ".json",publish=publish_new_file)

    @classmethod
    def load(cls,path,digest):
        try:
            data = json.loads(Path(path).read_text(encoding="utf8"))
            values = data["settings"]
            values["eyes"] = tuple(values["eyes"])
            plan = cls(**values)
            if (data["version"]!=1 or data["fps"]!=24 or data["model_sha256"]!=CHECKSUM
                    or data["sr_sha256"]!=(SR_HASH if plan.hd else None)):
                raise ValueError
        except (ValueError,TypeError,KeyError):
            raise ValueError("対応していない動作設定です。") from None
        if plan.source_sha256 != digest:
            raise ValueError("資料絵が設定と一致しません。作成時の画像を選んでください。")
        return plan

    def render(self,reference,output,check,progress,*,publish=None):
        from .story import portrait_take
        output = Path(output)
        if os.path.lexists(output):
            raise FileExistsError("動画の保存先を変更してください。")
        check()
        data = Path(reference).read_bytes()
        if sha256(data).hexdigest()!=self.source_sha256:
            raise ValueError("資料絵が変更されました。開き直してください。")
        output = usable_path(output)  # 動作設定は動画より先に書くので、書けない保存先は、ここで替える
        sidecar = output.with_suffix(".motion.json")
        created = not sidecar.exists()
        if created:
            self.save(sidecar)
            mark_unfinished(sidecar,video=output)
        elif self.load(sidecar,self.source_sha256)!=self:
            raise FileExistsError("異なる動作設定があります。別名で保存してください。")
        finished = False
        try:
            progress(f"動作設定を保存しました  {sidecar}")
            with work_folder(near=output) as tmp:
                source = Path(tmp)/"reference"
                source.write_bytes(data)
                settings = dict(full=self.full,strength=self.strength,nod=self.nod)
                if self.breeze:
                    settings["breeze"] = self.breeze
                if self.seed is not None:
                    settings["seed"] = self.seed
                result = portrait_take(source,self.eyes,self.direction,self.smile,self.seconds,output,
                                       check,progress,hd=self.hd,acting=settings,**({"publish":publish} if publish else {}))
                finished = not isinstance(result,Path) or result == output
                if not finished:  # 頼まれた所に書けず、別の場所に保存された。設定も動画の隣に移す
                    try:
                        self.save(Path(result).with_suffix(".motion.json"))
                    except OSError as exc:  # 動画はできているので、失敗にしない
                        debuglog.write("動作設定を動画の隣に保存できませんでした", f"{result}: {exc}")
                return result
        finally:
            # 停止も例外で届く。動画が無いまま残さないよう、今回作った設定だけを消す。
            if created and not finished:
                try:
                    sidecar.unlink(missing_ok=True)
                except OSError as exc:  # 外したドライブなど。できた動画や、元の失敗の理由を隠さない
                    debuglog.write("使わない動作設定を消せませんでした", f"{sidecar}: {exc}")
            unmark_unfinished(sidecar)
