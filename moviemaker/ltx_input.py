"""Keep the reference pixels unchanged before handing them to Diffusers."""

def reference_size(width, height):
    target = ((width + 31) // 32 * 32, (height + 31) // 32 * 32)
    if min(width, height) <= 0 or not any(target[0] <= w and target[1] <= h
                                           for w, h in ((512,768),(768,512),(640,640))):
        raise ValueError("資料絵が LTX-Video の上限を超えます。元絵を縮小せず停止しました。")
    return target


def pad_reference(image, size):
    from PIL import Image
    required = reference_size(*image.size)
    target = reference_size(*size)
    if target != tuple(size) or any(actual < need for actual, need in zip(size, required)):
        raise ValueError("資料絵の原寸と LTX-Video の動画サイズが一致しません。")
    if tuple(size) == image.size:
        return image
    out = Image.new(image.mode, size, image.getpixel((0, 0)))
    out.paste(image, ((size[0] - image.width)//2, (size[1] - image.height)//2))
    return out
