"""SD-Turbo の重みを小さいまま持ち、計算する層の分だけを 32 ビットに戻して動かす。

CPU の計算には 32 ビットの重みが要る。全部を 32 ビットで持つと約 6 GB になり、メモリー 8 GB の PC では作成の途中で止まる。
層の計算の直前に戻し、同じ作業場所を使い回すと、要るのは「小さいままの重み」と「いちばん大きい層 1 つ分」だけになる。
PC によって道を分けず、どの PC でも同じ作り方にする。計算が 32 ビットなので、古い CPU でも遅くならない。

重みは 2 通りの形で届く。
- 同梱の物: 8 ビットの整数と、出力 1 つごとの倍率（名前の終わりが SCALE）。tools/build_models.py が pack で作る。
- 取得した物（配布元の 16 ビット）: そのまま。32 ビットへは誤差なしで戻るので、できる絵は 32 ビットで読んだときと同じ。

AI 用の Python の側（generate_ai.py）と、同梱の物を作る側の両方が使う。moviemaker のほかのモジュールを読まない。
"""
from pathlib import Path

SCALE = ".scale8"  # 8 ビットにした重みの隣に置く、倍率の名前の終わり


class Damaged(ValueError):
    """重みのファイルの中身が、モデルの形と合わない。model_broken は、アプリに照合と取り直しをさせる印（generate_ai.tell_broken）。"""
    model_broken = True


def pack(name, weight):
    """重み 1 つを、8 ビットの整数と倍率にして返す（保存する名前と値の組）。出力 1 つごとに倍率を変え、値の小さい出力の細かさを残す。

    最大の値だけから倍率を決める。足し算の順で結果が変わる決め方だと、作る PC によってファイルの中身が変わり、照合の値が合わなくなる。
    """
    import torch
    weight = weight.float()
    scale = weight.abs().amax(dim=tuple(range(1, weight.dim())), keepdim=True).clamp_min(1e-12) / 127
    return {name: (weight / scale).round().clamp(-127, 127).to(torch.int8), name + SCALE: scale}


def packs(name, weight):
    """8 ビットにする重みか。偏りや正規化の値は、全体の大きさに効かないうえ、少しの違いが絵の全体に出るので、そのまま残す。"""
    return name.endswith(".weight") and weight.dim() in (2, 4)


class _Workspace:
    """層の重みを 32 ビットに戻して置く、使い回しの場所。層ごとに確保し直すと、その分だけ 1 枚が遅くなる。"""

    def __init__(self):
        self.room = None

    def dense(self, module):
        import torch
        kept, scale = module.kept, module.scale8
        if scale is None and kept.dtype == torch.float32:
            return kept
        if self.room is None or self.room.numel() < kept.numel():
            self.room = torch.empty(kept.numel(), dtype=torch.float32)
        out = self.room[:kept.numel()].view(kept.shape)
        return torch.mul(kept, scale, out=out) if scale is not None else out.copy_(kept)


def _light(module, workspace):
    """1 つの層を、小さいままの重みで動く物に替える。重みの場所（kept、scale8）は、load が入れる。"""
    from torch import nn
    from torch.nn import functional

    # 大きさや型を weight から読む部品がある。中身は小さいままの物なので、計算には使わない
    class Linear(nn.Linear):
        weight = property(lambda self: self.kept)

        def forward(self, x):
            return functional.linear(x, workspace.dense(self), self.bias)

    class Conv2d(nn.Conv2d):
        weight = property(lambda self: self.kept)

        def forward(self, x):
            return self._conv_forward(x, workspace.dense(self), self.bias)

    class Embedding(nn.Embedding):
        weight = property(lambda self: self.kept)

        def forward(self, ids):
            # 表の全体は戻さず、読んだ語の行だけを戻す
            rows = self.kept[ids].float()
            return rows if self.scale8 is None else rows * self.scale8[ids]

    del module._parameters["weight"]
    module.kept = module.scale8 = None
    module.__class__ = {nn.Linear: Linear, nn.Conv2d: Conv2d, nn.Embedding: Embedding}[type(module)]


def lighten(model):
    """重みを入れ終えた model を、小さいままの重みで CPU の計算ができる形に替えて返す。16 ビットの重みは、写さずにそのまま使う。"""
    import torch
    from torch import nn
    workspace = _Workspace()
    for module in list(model.modules()):
        if type(module) in (nn.Linear, nn.Conv2d, nn.Embedding):
            weight = module.weight.data
            _light(module, workspace)
            module.kept = weight
        for kind, value in module._parameters.items():
            if value is not None and value.is_floating_point():  # 偏りと正規化の値は小さいので、32 ビットで持つ
                module._parameters[kind] = nn.Parameter(value.data.to(torch.float32), requires_grad=False)
    return model.eval()


def load(model, path, device="cpu", dtype=None):
    """空の model（メモリーを取らない形で作った物）に、path の重みを入れて返す。

    device が CPU なら、重みを小さいまま持つ。GPU なら、GPU のメモリーに載る dtype（16 ビット）に戻して入れる。
    """
    import torch
    from safetensors import safe_open
    from torch import nn
    workspace, places = _Workspace(), dict(model.named_modules())
    left = {name for name, _ in model.named_parameters()}
    with safe_open(str(Path(path)), framework="pt", device="cpu") as stored:
        names = set(stored.keys())
        for name in stored.keys():
            if name.endswith(SCALE):
                continue
            place, _, kind = name.rpartition(".")
            module = places.get(place)
            if module is None or kind not in module._parameters:
                if module is not None and kind in module._buffers:
                    module._buffers[kind] = stored.get_tensor(name).to(device)
                    continue
                raise Damaged(f"モデルに無い重みです: {name}")
            weight = stored.get_tensor(name)
            scale = stored.get_tensor(name + SCALE) if name + SCALE in names else None
            left.discard(name)
            if str(device) == "cpu" and kind == "weight" and type(module) in (nn.Linear, nn.Conv2d, nn.Embedding):
                _light(module, workspace)
                module.kept, module.scale8 = weight, scale
                continue
            if scale is not None:
                weight = weight.to(device).float() * scale.to(device)
            weight = weight.to(device=device, dtype=dtype or torch.float32)
            module._parameters[kind] = nn.Parameter(weight, requires_grad=False)
    if left:
        raise Damaged(f"モデルの重みが足りません: {sorted(left)[0]}")
    return model.eval()
