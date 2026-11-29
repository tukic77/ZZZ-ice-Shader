"""Minimal image-loader shim used by engine.core.img() when wardrobe_texture_files map is supplied.
Reuses existing bpy.data.images by normalized path + colorspace to prevent RAM/VRAM duplication leaks.
"""
import os
import bpy


def load_image(params, name, noncolor):
    cache = params.setdefault("_wardrobe_images", {})
    key = (name, noncolor)
    if key in cache:
        im = cache[key]
        try:
            _ = im.name
            return im
        except ReferenceError:
            cache.pop(key, None)

    path = params["wardrobe_texture_files"][name]
    norm_path = os.path.normcase(os.path.abspath(bpy.path.abspath(path)))
    desired_cs = "Non-Color" if noncolor else "sRGB"

    # Reuse an already-loaded image with matching path and colorspace to avoid duplicate VRAM/RAM buffers
    for existing in bpy.data.images:
        if existing.source != "FILE" or not existing.filepath:
            continue
        if existing.colorspace_settings.name != desired_cs:
            continue
        ex_path = os.path.normcase(os.path.abspath(bpy.path.abspath(existing.filepath)))
        if ex_path == norm_path and existing.size[0] > 0:
            existing.alpha_mode = "CHANNEL_PACKED"
            cache[key] = existing
            return existing

    image = bpy.data.images.load(path, check_existing=False)
    if min(image.size) <= 0:
        raise ValueError("图片无法解码：" + name + " — " + path)
    image.colorspace_settings.name = desired_cs
    image.alpha_mode = "CHANNEL_PACKED"
    image["zzz_wardrobe_slot"] = name
    cache[key] = image
    return image
